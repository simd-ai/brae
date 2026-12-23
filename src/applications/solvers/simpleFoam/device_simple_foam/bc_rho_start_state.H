// rhoSimpleFoam's start: p's held patch values for the thermo, the start state after the thermo
// In place in device_simple_foam.cu, at namespace scope.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
    // p's patch values as the field holds them: the blend of its coefficients, but on the freestream faces the stored
    // values (pbStored_: the file's until the first evaluate, then what each evaluate or relaxation left). OpenFOAM's thermo
    // (heRhoThermo::calculate's rho_b, psiThermo's psi_b*p_b) and EEqn's Ekp (EEqn.H:9, p/rho) read p.boundaryField(),
    // which before p's first update is the file's value, while the coefficients are the dictionary constructor's
    // (valueFraction 0, freestreamPressureFvPatchScalarField.C:61), so their blend there is the cell's value. From an
    // evaluate on the two agree. MEASURED on the VFUV rhoSimpleFoam freestreamBC rows restarted at iteration 10 (top with
    // inflow, heRhoThermo; Arrhenius 6842232): 5.818e-07 (U_top_fixed) and 4.170e-07 (U_top_table) off OpenFOAM's
    // restart with the blend; 7.208e-08 on the table with the seed 0.5 (6842762), and OpenFOAM run from brae's
    // iteration-10 write equals OpenFOAM's own restart (a local v2412 run); with Ekp's p alone held, 6.821e-07 and
    // 5.150e-07 (6842758); with every read here held, 3.279e-13 and 4.252e-13, freestreamVelocity-restart 4.723e-08 ->
    // 6.668e-13 (6843172, 6843177). CONTROL BRAE_CONTROL_RHO_FREESTREAM_P_COEFFS=1: the blend, as before
    void DeviceSimpleSolver::pBoundaryHeld(DeviceBuffer<scalar>& pb)
    {
        deviceBCValue(dbP_, dp_, pb);
        static const bool coeffs = std::getenv("BRAE_CONTROL_RHO_FREESTREAM_P_COEFFS") != nullptr;
        if (freestreamStored() && !coeffs && pbStored_.size() == pb.size())
        {
            deviceStoredFreestreamValues(dbP_, pbStored_, pb);
        }
    }

    void DeviceSimpleSolver::revalidateAfterThermo(const std::vector<scalar>* rhoBndSeed)
    {
        if (!compressible_) return;
        // The pair's start flux. OF's compressibleCreatePhi.H builds phi = linearInterpolate(rho*U) & mesh.Sf() on every
        // face, the pair's the coupled interpolation (surfaceInterpolationScheme.C:284-292); the constructor built the
        // pair's from U alone (interfaceFlux there), before there was a rho, so the first momentum assembly convected
        // a volumetric flux across the pair beside a mass flux everywhere else. MEASURED on the rhoSimpleFoam/cyclic row's
        // case started from U (20 1 0), so the start flux crosses the pair: U 1.1e-04 from OpenFOAM's after iteration 1
        // under this control, 1.5e-12 without it (Arrhenius 6708649, 6708648; the row itself starts with none crossing).
        // CONTROL BRAE_CONTROL_RHO_CYCLIC_START_VOLUMETRIC=1: the volumetric flux, as before.
        static const bool rhoCycStartVol = std::getenv("BRAE_CONTROL_RHO_CYCLIC_START_VOLUMETRIC") != nullptr;
        // Not over a pair's flux the driver restored from the written phi: phi is READ_IF_PRESENT
        // (compressibleCreatePhi.H:38-49), so a restart's pair keeps the conservative flux the previous run ended with, and
        // linearInterpolate(rho*U) & Sf is only the absent file's fallback. This rebuilt the pair's flux over the restore.
        // MEASURED on the bc rows' rhoSimpleFoam baffles restarted at step 10, the pair's flux at the top of step 11 against
        // the run straight through (relative L2): fixedJump 2.9e-04, uniformJump 7.6e-03, fixedJumpAMI 3.7e-04 and
        // uniformJumpAMI 7.7e-03 rebuilt, below 1e-13 restored (Arrhenius 6798411). CONTROL
        // BRAE_CONTROL_RHO_RESTART_PAIR_FLUX_REBUILT=1: the cyclic and AMI pairs' flux rebuilt from rho*U over the restore,
        // as before
        static const bool restartPairFluxRebuilt = std::getenv("BRAE_CONTROL_RHO_RESTART_PAIR_FLUX_REBUILT") != nullptr;
        if (hasCyclic_ && !rhoCycStartVol && (!cycPhiFromFile_ || restartPairFluxRebuilt))
        {
            DeviceBuffer<scalar> rhoU[3];
            for (int k = 0; k < 3; ++k)
            {
                deviceHadamard(rhoU[k], th_.rho, Uk_[k]);
            }
            if (cyc_.rotational)
            {
                deviceCyclicFluxRot(cyc_, rhoU[0], rhoU[1], rhoU[2]);
            }
            else
            {
                interfaceFlux(cyc_, rhoU[0], rhoU[1], rhoU[2]);
            }
        }
        // ...and the AMI pair's: the same linearInterpolate(rho*U) & Sf, its coupled interpolation the AMI's
        // (w*(rho U)_own + (1-w)*sum_k w_k (rho U)_nbr_k, cyclicAMIFvPatchField::patchNeighbourField), where the constructor
        // took fvc::flux(U). Not over a flux the constructor restored from the written phi (READ_IF_PRESENT,
        // compressibleCreatePhi.H). CONTROL BRAE_CONTROL_RHO_AMI_START_VOLUMETRIC=1: the volumetric flux, as before.
        static const bool rhoAmiStartVol = std::getenv("BRAE_CONTROL_RHO_AMI_START_VOLUMETRIC") != nullptr;
        if (hasAMI_ && (!amiPhiFromFile_ || restartPairFluxRebuilt) && !rhoAmiStartVol)
        {
            DeviceBuffer<scalar> rhoU[3];
            for (int k = 0; k < 3; ++k)
            {
                deviceHadamard(rhoU[k], th_.rho, Uk_[k]);
            }
            interfaceFlux(ami_, rhoU[0], rhoU[1], rhoU[2]);
        }
        // Same three steps the outer iteration runs, in the same order, so this is OF's validate() with
        // the state OF has at that point -- not a special startup path that could drift from the real one.
        deviceThermoTBoundary(dbP_, dp_, dbHe_, th_.he, tc_, &th_.T, &TFixMask_, &TFixBnd_, TBnd_);
        {
            // the thermo's constructor's rho_b, on p's patch values as read (pBoundaryHeld)
            DeviceBuffer<scalar> pbHeld;
            pBoundaryHeld(pbHeld);
            deviceThermoRhoBoundaryFromValues(pbHeld, TBnd_, tc_, rhoBnd_);
        }
        // Seed the solver rho field's BOUNDARY half, and its prevIter, so the first rho.relax() blends
        // toward the same state OF's does. Seeding prevIter lazily on first use instead makes the first
        // relaxation a no-op and leaves the unrelaxed density in place for the whole run.
        //
        // OF: `volScalarField rho(IOobject("rho", ..., READ_IF_PRESENT, AUTO_WRITE), thermo.rho())`.
        // Present on disk -> the stored field wins, boundary included; absent -> thermo.rho().
        // A seed of another size is a driver's defect, not an absent file: it used to fall to thermo.rho() here unseen
        if (rhoBndSeed && rhoBndSeed->size() != static_cast<std::size_t>(dbP_.n))
        {
            throw std::runtime_error("brae: the registered rho's boundary read from the rho file carries "
                                     + std::to_string(rhoBndSeed->size()) + " values for "
                                     + std::to_string(dbP_.n) + " non-coupled boundary faces");
        }
        if (rhoBndSeed)
        {
            rhoBndP_.copyFrom(*rhoBndSeed);
            rhoBndPPrev_.copyFrom(*rhoBndSeed);
        }
        else
        {
            deviceCopy(rhoBndP_, rhoBnd_);
            deviceCopy(rhoBndPPrev_, rhoBnd_);
        }
        // ...and rho on a fan's or porousBafflePressure's pair, which their jump reads (jumpPairRho), on a start with no rho
        // file: createFields' copy of thermo.rho() (createFields.H:12-23), which heRhoThermo::calculate forms there as
        // rho(p_b, T_b) (heRhoThermo.C:102-140), p_b the owner patch's `value` (setJumpPairStartPressure) and T_b T's cyclic
        // evaluate of the cells (cyclicFvPatchField.C:75-78), he_b = HE(p_b, T_b) there (heThermo.C:75-85) inverting to the
        // same T_b. A rho file's cyclic patch evaluates on construction instead, the coupled interpolation jumpPairRho takes
        // from the cells
        if (compressible_ && !rhoBndSeed)
        {
            const std::vector<scalar> Tc = th_.T.host();
            for (FanPair& f : fanPairs_)
            {
                if (!f.isFan && f.spec.kind != JumpCyclicSpec::Kind::Porous)
                {
                    continue;
                }
                // without a `value` the constructor evaluates, and its updateCoeffs looks the flux up before
                // compressibleCreatePhi.H has registered it (fanFvPatchField.C:121-124, porousBafflePressureFvPatchField.C:
                // 78-84, 136): OpenFOAM stops there
                if (f.pStart.size() != static_cast<std::size_t>(f.n))
                {
                    throw std::runtime_error("brae: rhoSimpleFoam: " + std::string(f.isFan ? "fan" : "porousBafflePressure")
                                             + " on patch '" + fvp_[static_cast<std::size_t>(f.ownPatch)].name
                                             + "' has no `value` on a start without a rho file; rho's start on the pair "
                                             "is thermo's rho(p_b, T_b) at that value. Refused.");
                }
                const std::size_t n = static_cast<std::size_t>(f.n);
                f.rhoStart.resize(n);
                for (std::size_t i = 0; i < n; ++i)
                {
                    const std::size_t o = static_cast<std::size_t>(f.ownCells[i]);
                    const std::size_t nb = static_cast<std::size_t>(f.nbrCells[i]);
                    const scalar Tb = f.ownW[i]*Tc[o] + (scalar(1) - f.ownW[i])*Tc[nb];
                    f.rhoStart[i] = f.pStart[i]/(tc_.R*Tb);
                }
            }
            // ...and on a swirlFanVelocity pair, whose first calcFanJump divides by it (swirlPairRho): p_b the owner's p
            // as constructed (setSwirlStartPressure), T_b the same evaluate
            for (SwirlPair& s : swirlPairs_)
            {
                const std::size_t n = static_cast<std::size_t>(s.n);
                s.rhoStart.resize(n);
                for (std::size_t i = 0; i < n; ++i)
                {
                    const std::size_t o = static_cast<std::size_t>(s.ownCells[i]);
                    const std::size_t nb = static_cast<std::size_t>(s.nbrCells[i]);
                    const scalar Tb = s.ownW[i]*Tc[o] + (scalar(1) - s.ownW[i])*Tc[nb];
                    s.rhoStart[i] = s.pOwn[i]/(tc_.R*Tb);
                }
            }
        }
        // Same density rule as the per-iteration update in rhoSimpleStep (see the long note there): OF's
        // flowRateInletVelocity looks up the REGISTERED rho, which createFields.H has already built by the
        // time U's patches evaluate, so seed avgU from the solver rho -- rhoBndP_, just set above.
        updateFlowRateInlets();
        validateTurbulence();
    }
