// set-up: which per-step updates run (PIOV, symmetry, the shared diagonal, flowRateInlet, totalPressure)
// In place in device_simple_foam.cu, inside DeviceSimpleSolver::DeviceSimpleSolver.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
        // any pressureInletOutletVelocity (directionMixed) U patch present -> run its per-step updateCoeffs.
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            if (U.boundary[pi]->bcCategory() == 6)
            {
                hasPiov_ = true;
                break;
            }
        // any slip/symmetry U patch -> run its per-step updateCoeffs (general non-axis-aligned normal).
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            if (U.boundary[pi]->isSymmetry())
            {
                hasSym_ = true;
                break;
            }
        // ...and the SHARED DIAGONAL's question, which is a different one: does any patch give the
        // three components DIFFERENT boundary coefficients? See DeviceSimpleSolver::hasCmptBC_.
        // A directionMixed's are too: its fixed components take a fixedValue's and its free ones a fixedGradient's (the
        // transform diagonal sqrt|vf_kk|, directionMixedFvPatchField.C:178-199), and fvMatrix::relax adds cmptMax(cmptMag)
        // of them and removes cmptMin (fvMatrix.C:1145-1150, 1218-1238). MEASURED on the bc rows' inlet (x fixed, y and z
        // zero-gradient) with iC[0] folded alone: p 1.2e-02 (simpleFoam), 1.7e-02 (pimpleFoam), U 1.1e-03 (rhoSimpleFoam)
        // from OpenFOAM at step 20 (Arrhenius 6740246). CONTROL BRAE_CONTROL_DIRECTION_MIXED_SHARED_DIAG=1: iC[0] alone
        static const bool dmixSharedDiag = std::getenv("BRAE_CONTROL_DIRECTION_MIXED_SHARED_DIAG") != nullptr;
        hasCmptBC_ = hasSym_ || hasWedge_ || hasPiov_ || (hasDirectionMixedU_ && !dmixSharedDiag);
        // flowRateInletVelocity, EITHER form: one masked-magSf buffer per such patch, plus the outward
        // normals over all boundary faces. Both are geometric and built once.
        {
            std::vector<scalar> nx, ny, nz;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    nx.push_back(fvp[pi].nf[i].x);
                    ny.push_back(fvp[pi].nf[i].y);
                    nz.push_back(fvp[pi].nf[i].z);
                }
            }
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                // isFlowRateInlet(), not bcCategory() == 9. bcCategory reports 9 for the MASS form and a
                // plain fixedValue 1 for the VOLUMETRIC one, so keying on 9 built no mask for a
                // volumetricFlowRate inlet and it was never updated at all: measured on
                // validation/rhoFRvol as an inlet frozen at the file's seed 5 against OpenFOAM's 5.166,
                // U 1.10e-02 at iteration 1 and 3.27e-02 at 20 -- it locks in rather than washing out,
                // because the case simply runs at the wrong flow rate forever.
                if (!U.boundary[pi]->isFlowRateInlet()) continue;
                hasFlowRate_ = true;
                std::vector<scalar> mask(nx.size(), 0.0);
                label bi = 0;
                for (std::size_t pj = 0; pj < fvp.size(); ++pj)
                {
                    if (isCoupledInterfaceType(fvp[pj].type)) continue;
                    for (label i = 0; i < fvp[pj].size; ++i, ++bi)
                        if (pj == pi) mask[bi] = fvp[pj].magSf[i];
                }
                frMagSf_.emplace_back();
                frMagSf_.back().copyFrom(mask);
                // OF re-reads flowRate_->value(t) each call; steady + constant -> the seeded value. It is
                // recovered from the seeded BC rather than re-parsed: avgU*sum(rho_seed*magSf) = -mdot.
                frPatches_.push_back(FlowRatePatch{U.boundary[pi]->flowRateValue(),
                                                   U.boundary[pi]->flowRateIsMass(),
                                                   U.boundary[pi]->flowRateRhoInlet(),
                                                   U.boundary[pi]->patchName()});
                const auto* fr = dynamic_cast<const FlowRateInletVelocityPatchField*>(U.boundary[pi].get());
                frPatches_.back().thermoRho = fr && fr->flowRateIsMass() && fr->densityField() == "thermo:rho";
            }
            if (hasFlowRate_) { frNx_.copyFrom(nx); frNy_.copyFrom(ny); frNz_.copyFrom(nz); }
        }
        // any totalPressure p patch -> recompute its fixedValue refValue each step from the patch velocity + flux.
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            if (p.boundary[pi]->bcCategory() == 7)
            {
                hasTotalP_ = true;
                break;
            }
