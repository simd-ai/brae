// inter_device_bc_prgh_updates.H -- p_rgh's patch updates: constrainPressure and the fvMatrix updateCoeffs
//
// PART OF runInterFoamDevice (inter_driver_device.cu), INCLUDED IN PLACE inside it; not a standalone header.
// p_rgh's patch updates at each pressure assembly: constrainPressure (pEqn.H:39; fixedFluxPressure's gradient,
// prghPermeableAlphaTotalPressure rebuilt inside it), and the fvMatrix constructor's updateCoeffs (fvMatrix.C:396,
// pEqn.H:43-46): rAUf on the patches, the totalPressure family, syringePressure and plenumPressure, the prgh family,
// the coded and expression patches, porousBafflePressure's, uniformJump's and fan's jumps.
//
// These lines were cut verbatim from inter_driver_device.cu by tools/split/split_interfoam_bc.py. They compile in the
// enclosing function's scope, read and write its locals, and the names they declare stay in scope after the
// #include. A change here is a change to that function; tools/split/check_tu_identity.py compares the
// translation unit with an unsplit one.
//
// ---- inter_driver_device.cu, verbatim ----
        hookPart.emplace("p hook: constrainPressure (the prescribed gradients)");
        // constrainPressure: a fixedFluxPressure gradient is PRESCRIBED from phiHbyA, and brae refuses
        // to assemble one that has not been set. rAUf is taken PER FACE from the full array.
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            const FvPatch& q = fvp[pi];
            // the device's phiHbyA and rAUf arrays have no coupled patch in them, and a cyclic never
            // prescribes a gradient anyway
            if (isCoupledInterfaceType(q.type)) continue;
            if (f.p_rgh.boundary[pi]->updateableSnGrad())
            {
                if (!hostsPatch(pi) && q.size > 0)
                {
                    throw std::runtime_error(
                        "brae interFoam (device): p_rgh patch `" + q.name + "` prescribes its gradient and is "
                        "an `empty` patch, whose faces the host does not hold here.");
                }
                const std::vector<scalar>& hB = hBp[pi];
                const std::vector<scalar>& rA = rAp[pi];
                // (phiHbyA_b - (Sf_b & U_b))/(magSf_b*rAUf_b): the VELOCITY's flux, not the stored
                // phi_b -- see pressureCorrector, and tests/interfoam_waves_vs_openfoam.sh for what
                // the difference is worth on a patch whose U_b changes. f.U's patch values are current:
                // updateUBoundary ran after the last corrector.
                const std::vector<vector>& ub = f.U.boundary[pi]->value();
                std::vector<scalar> sn(static_cast<std::size_t>(q.size));
                for (label i = 0; i < q.size; ++i)
                {
                    const scalar SfU = dot(g.Sf()[q.start + i], ub[i]);
                    sn[i] = (hB[static_cast<std::size_t>(i)] - SfU) / (q.magSf[i] * rA[static_cast<std::size_t>(i)]);
                }
                // prghPermeableAlphaTotalPressure rebuilds its refValue and valueFraction INSIDE
                // updateSnGrad, from rho, phi and U on the patch and gh at the face centres
                // (...FvPatchScalarField.C:151-212), which the host pEqn does at this same point
                // (inter_peqn_cpp.cu:761-771). The phi is the field as it stands -- the last
                // corrector's, which the step's last pushFlux unflattened into f.phi -- not phiHbyA.
                if (f.p_rgh.boundary[pi]->isPrghPermeableAlphaTotalPressure())
                {
                    if (f.rhoBnd.size() <= pi || f.ghfBoundary.size() <= pi || f.phi.boundary.size() <= pi)
                    {
                        throw std::runtime_error(
                            "brae interFoam (device): p_rgh patch `" + q.name + "` is a "
                            "prghPermeableAlphaTotalPressure, which needs rho's patch values, gh at the "
                            "patch's face centres and phi on the patch, and the driver has none for it.");
                    }
                    f.p_rgh.boundary[pi]->updatePermeableTotalPressure(f.rhoBnd[pi], f.phi.boundary[pi], ub,
                                                                       f.ghfBoundary[pi]);
                }
                f.p_rgh.boundary[pi]->updateSnGrad(sn);
            }
        }
        hookPart.emplace("p hook: rAUf a patch, totalPressure and the baffle's jump");
        // rAUf on the patches: the device's array on an uncoupled one, fvc::interpolate(rAU) -- the two cells'
        // rAU on the pair's own weights -- on a coupled one, which the device's array does not carry
        std::vector<std::vector<scalar>> rfB(fvp.size());
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            const FvPatch& q = fvp[pi];
            if (isCoupledInterfaceType(q.type))
            {
                for (label i = 0; i < q.size; ++i)
                {
                    rfB[pi].push_back(coupledLinear(q, i, rAUc));
                }
                continue;
            }
            // the device's own array's run for this patch; nothing for a patch the host does not handle
            rfB[pi] = std::move(rAp[pi]);
        }
        // totalPressure's updateCoeffs, where the fvMatrix constructor runs it. f.U's patch values and
        // f.phi's are current (updateUBoundary ran after the last corrector and pushed the flux); a
        // totalPressure patch is never a contact-angle wall, so f.rhoBnd is exact on it.
        updatePressurePatchesFromVelocity(f.p_rgh, f.U, &f.rhoBnd, fvp);
        // ...and syringePressure's and plenumPressure's, on the same current flux and U
        updatePressureFamilyState(f.p_rgh, f.U, f.phi, fvp);
        // ...and U10's prghPressure, prghTotalPressure, alphaFixedPressure and phaseHydrostaticPressure, from the same
        // rho, flux and U, as the host pEqn does at the same point
        updatePrghFamily(f.p_rgh, f.U, f.phi, &f.rhoBnd, &f.g, f.ghRefValue, fvp);
        // ...and the coded and expression p_rgh patches' (inter_coded_bc_cpp.cuh), on p_rgh's cells as the last
        // corrector left them in f.p_rgh.internal
        coded.prghAssembly(stepTime, stepDeltaT);
        // porousBafflePressure::updateCoeffs, which the fvMatrix constructor runs at THIS assembly:
        // the OWNER's jump from phi as it stands -- the last corrector's, not phiHbyA -- and from the
        // stored patch values of the laminar nu and of rho; the other side takes the owner's. The
        // host pEqn does this inside its own corrector loop (inter_peqn_cpp.cu:723-740); on the
        // device the assembly is split across the hook and the step, and this is the hook's half.
        // Without it the jump stays at the file's value and the device ran the PLAIN-CYCLIC answer --
        // measured on the gate's `jump` profile, alpha 4.9e-02 and U 45% from the host, which is
        // exactly the control's distance.
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (!fvp[pi].owner || !f.p_rgh.boundary[pi]->isPorousBafflePressure()) continue;
            if (f.rhoBnd.size() <= pi || f.nuBnd.size() <= pi)
            {
                throw std::runtime_error(
                    "brae interFoam (device): p_rgh patch `" + fvp[pi].name + "` is a "
                    "porousBafflePressure, which needs the patch values of rho and of the mixture's "
                    "laminar nu, and the driver has none for it.");
            }
            const std::vector<scalar> jump = f.p_rgh.boundary[pi]->porousBaffleJump(
                namedPatchFlux(f.p_rgh.boundary[pi]->fluxName(), pi, fvp[pi].name, f.phi, &f.rhoPhi),
                f.nuBnd[pi], f.rhoBnd[pi]);
            f.p_rgh.boundary[pi]->setOwnerJump(jump);
            f.p_rgh.boundary[static_cast<std::size_t>(fvp[pi].nbrPatch)]->setOwnerJump(jump);
        }
        // ...and uniformJump's, its table at the step's time (uniformJumpFvPatchField.C:111-125), as the host pEqn does
        updateUniformJumps(f.p_rgh.boundary, fvp);
        // ...and a fan's, its curve at the owner's flux as it stands (fanFvPatchFields.C:44-161), as the host pEqn does.
        // CONTROL BRAE_CONTROL_FAN_JUMP_IGNORED=1: none
        static const bool fanIgnored = std::getenv("BRAE_CONTROL_FAN_JUMP_IGNORED") != nullptr;
        for (std::size_t pi = 0; pi < fvp.size() && !fanIgnored; ++pi)
        {
            const FanCurve* fc = f.p_rgh.boundary[pi]->fanCurve();
            if (!fvp[pi].owner || !fc || !f.p_rgh.boundary[pi]->coupled()) continue;
            const std::vector<scalar> jump = fc->jump(
                fvp[pi], namedPatchFlux("phi", pi, fvp[pi].name, f.phi, &f.rhoPhi));
            f.p_rgh.boundary[pi]->setOwnerJump(jump);
            f.p_rgh.boundary[static_cast<std::size_t>(fvp[pi].nbrPatch)]->setOwnerJump(jump);
        }
