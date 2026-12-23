// set-up: U's patch kinds the corrector reads (wedge, inletOutlet, fixedGradient, permeable, pressure-driven inlets,
// fixedFluxExtrapolatedPressure)
// In place in device_simple_foam.cu, inside DeviceSimpleSolver::DeviceSimpleSolver.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            if (U.boundary[pi]->wedgeFaceT())   // axisymmetric wedge: the value is the ROTATED cell value
            {
                hasWedge_ = true;
                break;
            }
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            if (U.boundary[pi]->bcCategory() == 3)   // inletOutlet
            {
                hasInletOutletU_ = true;
                break;
            }
        // U's fixedGradient faces, where HbyA keeps its own extrapolated value (see fgHbyAMaskU_)
        {
            std::vector<label> fg;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                const bool isFg = dynamic_cast<const FixedGradientPatchField<vector>*>(U.boundary[pi].get()) != nullptr
                               && U.boundary[pi]->assignable();
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    fg.push_back(isFg ? 1 : 0);
                }
                hasFixedGradientU_ = hasFixedGradientU_ || (isFg && fvp[pi].size > 0);
            }
            if (hasFixedGradientU_)
            {
                fgHbyAMaskU_.copyFrom(fg);
            }
        }
        // U's permeableAlphaPressureInletOutletVelocity faces (see updatePermeableU). With `alpha` named its updateCoeffs
        // looks the phase fraction's patch field up (.C:160-163), which no field of these drivers is.
        {
            std::vector<label> pm;
            std::vector<scalar> nx;
            std::vector<scalar> ny;
            std::vector<scalar> nz;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                const auto* pa =
                    dynamic_cast<const PermeableAlphaPressureInletOutletVelocityPatchField*>(U.boundary[pi].get());
                if (pa && pa->alphaFieldName() != "none")
                {
                    throw std::runtime_error("brae: permeableAlphaPressureInletOutletVelocity on patch '" + fvp[pi].name +
                                             "' names `alpha " + pa->alphaFieldName() + "`, a phase fraction this "
                                             "single-phase solver does not have; OpenFOAM's lookup of it fails the same way");
                }
                // ...and its pressureInletOutletParSlipVelocity faces (2), the same update with the cells' tangential
                // velocity in the refValue (deviceUpdateParSlipPiov)
                const auto* ps =
                    dynamic_cast<const PressureInletOutletParSlipVelocityPatchField*>(U.boundary[pi].get());
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    pm.push_back(pa ? 1 : (ps ? 2 : 0));
                    nx.push_back(fvp[pi].nf[i].x);
                    ny.push_back(fvp[pi].nf[i].y);
                    nz.push_back(fvp[pi].nf[i].z);
                }
                hasPermeableU_ = hasPermeableU_ || ((pa || ps) && fvp[pi].size > 0);
                hasParSlipU_ = hasParSlipU_ || (ps && fvp[pi].size > 0);
            }
            if (hasPermeableU_)
            {
                permMaskU_.copyFrom(pm);
                permNx_.copyFrom(nx);
                permNy_.copyFrom(ny);
                permNz_.copyFrom(nz);
            }
        }
        // U's pressure-driven velocity inlets (see updatePressureFluxU)
        {
            std::vector<label> kind;
            std::vector<label> mask;
            std::vector<scalar> nk[3];
            std::vector<scalar> dk[3];
            std::vector<label> uStart;
            std::vector<label> uCount;
            label offset = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                const auto* pf = dynamic_cast<const PressureFluxVelocityPatchField*>(U.boundary[pi].get());
                const label k = pf ? static_cast<label>(pf->kind()) : 0;
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    kind.push_back(k);
                    mask.push_back(pf ? 1 : 0);
                    nk[0].push_back(fvp[pi].nf[i].x);
                    nk[1].push_back(fvp[pi].nf[i].y);
                    nk[2].push_back(fvp[pi].nf[i].z);
                    const vector d = (pf && !pf->direction().empty()) ? pf->direction()[i] : vector{0, 0, 0};
                    dk[0].push_back(d.x);
                    dk[1].push_back(d.y);
                    dk[2].push_back(d.z);
                }
                if (pf && pf->kind() == PressureFluxKind::InletUniform && fvp[pi].size > 0)
                {
                    uStart.push_back(offset);
                    uCount.push_back(fvp[pi].size);
                }
                hasPressureFluxU_ = hasPressureFluxU_ || (pf && fvp[pi].size > 0);
                offset += fvp[pi].size;
            }
            if (hasPressureFluxU_)
            {
                pfKindU_.copyFrom(kind);
                pfMaskU_.copyFrom(mask);
                std::vector<label> fixedKind(kind.size(), 0);
                for (std::size_t i = 0; i < kind.size(); ++i)
                {
                    const bool fixedValueKind = kind[i] == static_cast<label>(PressureFluxKind::Inlet)
                                             || kind[i] == static_cast<label>(PressureFluxKind::InletUniform)
                                             || kind[i] == static_cast<label>(PressureFluxKind::Directed);
                    fixedKind[i] = fixedValueKind ? 1 : 0;
                    pfHasFixedKind_ = pfHasFixedKind_ || fixedValueKind;
                }
                pfFixedU_.copyFrom(fixedKind);
                for (int c = 0; c < 3; ++c)
                {
                    pfN_[c].copyFrom(nk[c]);
                    pfDir_[c].copyFrom(dk[c]);
                }
                pfUniformStart_.copyFrom(uStart);
                pfUniformCount_.copyFrom(uCount);
            }
        }
        // p's fixedFluxExtrapolatedPressure faces where U fixes its value: HbyA keeps its cell's value there
        // (constrainHbyATakesU), where U's descriptor gave U_b
        {
            std::vector<label> mask;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                const bool cell = !U.boundary[pi]->assignable()
                               && !constrainHbyATakesU(*U.boundary[pi], *p.boundary[pi]);
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    mask.push_back(cell ? 1 : 0);
                }
                hasFfepP_ = hasFfepP_ || (cell && fvp[pi].size > 0);
            }
            if (hasFfepP_)
            {
                ffepMaskP_.copyFrom(mask);
            }
        }
