// set-up: the wall data and nut's patches (wall functions, calculated nut), the wall-face map
// In place in device_simple_foam.cu, inside DeviceSimpleSolver::DeviceSimpleSolver.
// It declares nutWallPatch, which the function reads after it.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
        wall_ = buildDeviceWallData(m, g, fvp, U, ctl_.turbWallPatch);
        wall_.refreshUw = wallVelocityMovesWithCells(U, fvp);
        applyEpsilonWallCoeffs();
        // a patch whose nut carries a wall function: a `wall` whose 0/nut condition is one (DeviceSimpleControls::nutWallFnPatch;
        // the patch type alone when the caller gave no mask). Every other patch's nut takes its own condition, a wall's included:
        // pimpleFoam/RAS/pitzDaily with upperWall a slip ground (U slip, k and epsilon zeroGradient, nut calculated) had its nut
        // there from nutkWallFunction where OpenFOAM's is Cmu k^2/epsilon of the patch values.
        // CONTROL BRAE_CONTROL_WALL_NUT_BY_PATCH_TYPE=1: every `wall` patch's nut from the wall function, as before
        static const bool wallNutByType = std::getenv("BRAE_CONTROL_WALL_NUT_BY_PATCH_TYPE") != nullptr;
        const auto nutWallPatch = [&](std::size_t pi)
        {
            if (fvp[pi].type != "wall")
            {
                return false;
            }
            return wallNutByType || ctl_.nutWallFnPatch.empty()
                || (pi < ctl_.nutWallFnPatch.size() && ctl_.nutWallFnPatch[pi]);
        };
        {   // DeviceBoundary face offset of each patch, for setPatchVelocity
            label st = 0;
            patchStart_.assign(fvp.size(), 0);
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                patchStart_[pi] = st;
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                st += fvp[pi].size;
            }
        }
        if (nut)
        {
            std::vector<label> cm, cs, fx;
            // nut's OWN boundaryField, in DeviceBoundary face order. OF evaluates a non-wall patch's
            // nut from this, never from the adjacent cell -- extrapolating is 607x wrong at a
            // `calculated` inlet (rhosimplefoam-ground-truth-port.md section 3).
            std::vector<scalar> nb;
            // EACH WALL'S OWN nut COEFFICIENTS per boundary face (NutWallFaceCoeffs): the nut patch's Cmu, kappa and E
            // (wallFunctionCoefficients.C:73-78, read by nutkWallFunctionFvPatchScalarField.C:43 and the nutU family through
            // nutWallFunctionFvPatchScalarField.C:46) and nutUBlendedWallFunction's n (nutUBlendedWallFunctionFvPatchScalarField
            // .C:173). The kernels took the model's keCoeffs (or saCoeffs) on every wall: a patch's own value was announced
            // and not applied, and RNGkEpsilon's Cmu 0.0845 stood in for the wall function's 0.09. See
            // tests/bc_rows/rows_wfcoeff.py for the measurement
            std::vector<scalar> fCmu25;
            std::vector<scalar> fKappa;
            std::vector<scalar> fE;
            std::vector<scalar> fYpl;
            std::vector<scalar> fN;
            // ...and the velocity laws' whole case per face (nutURough, atmNut, atmNutU: their entries and these coefficients,
            // nutWallLawCaseOf), where the driver took one patch's for every wall and refused a second wall's own
            std::vector<NutWallLawCase> lawFaces;
            bool anyLawFace = false;
            // atmNutkWallFunction's z0 per boundary face (AtmNutkWall::z0Bnd), and the faces of every atm nut patch whose
            // z0 is a table of time, which correctTurbulence rewrites once a step (applyAtmZ0Time)
            std::vector<scalar> atmZ0Bnd;
            bool anyAtmNutkFace = false;
            atmNutkZ0Slots_.clear();
            nutLawZ0Slots_.clear();
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                const label bndStart = static_cast<label>(atmZ0Bnd.size());
                const std::vector<scalar>* atmNutkZ0 = nut->boundary[pi]->atmNutkZ0();
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    atmZ0Bnd.push_back(atmNutkZ0 ? (*atmNutkZ0)[static_cast<std::size_t>(i)] : scalar(0));
                }
                anyAtmNutkFace = anyAtmNutkFace || atmNutkZ0 != nullptr;
                if (const Function1* z0t = nut->boundary[pi]->atmZ0Time())
                {
                    AtmZ0Slot sl;
                    sl.start = bndStart;
                    sl.count = fvp[pi].size;
                    sl.fn = *z0t;
                    (atmNutkZ0 ? atmNutkZ0Slots_ : nutLawZ0Slots_).push_back(std::move(sl));
                }
                const NutWallLawSpec* lawOf = nut->boundary[pi]->nutWallLaw();
                const bool lawPatch = lawOf && (lawOf->kind == static_cast<int>(NutWall::NutURough)
                                                || lawOf->kind == static_cast<int>(NutWall::AtmNut)
                                                || lawOf->kind == static_cast<int>(NutWall::AtmNutU));
                anyLawFace = anyLawFace || lawPatch;
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    lawFaces.push_back(lawPatch ? nutWallLawCaseOf(*nut->boundary[pi], static_cast<std::size_t>(i))
                                                : NutWallLawCase{});
                }
                const WallFunctionCoeffs& nwc = nut->boundary[pi]->wallCoeffs();
                const scalar nwcYpl = nwc.yPlusLam();
                const NutWallLawSpec* lawSpec = nut->boundary[pi]->nutWallLaw();
                const scalar blendedN = (lawSpec && lawSpec->kind == static_cast<int>(NutWall::Blended)) ? lawSpec->blendN
                                                                                                        : scalar(4);
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    fCmu25.push_back(std::pow(nwc.Cmu, 0.25));
                    fKappa.push_back(nwc.kappa);
                    fE.push_back(nwc.E);
                    fYpl.push_back(nwcYpl);
                    fN.push_back(blendedN);
                }
                const int nutCat = nut->boundary[pi]->bcCategory();
                const bool calc = !nutWallPatch(pi) && (nutCat == 2);
                // A non-wall `fixedValue` nut patch is NOT a `calculated` one and must not be lumped in
                // with it: `calculated` means "correctNut filled this in", so Cmu*k_b^2/eps_b is right
                // there, while `fixedValue` means the case PINNED it -- conventionally to 0 -- and the
                // read value is the only correct answer. brae used the adjacent CELL nut at such a patch.
                // Traced against the OF oracle on pimpleFoam/RAS/oscillatingInletPeriodicAMI2D: nu is
                // 1e-06 but Cmu*k^2/eps is 7.03e-04 in the first cell, so the inlet's momentum
                // internalCoeffs came out 704x OpenFOAM's (predicted 704.1, measured 703.1) -- which is
                // where that case's H(), and everything downstream of it, went wrong.
                const bool nutFixed = !nutWallPatch(pi) && (nutCat == 1);
                if (nutFixed) hasNutFixed_ = true;
                if (calc) hasNutCalc_ = true;
                const std::vector<scalar>& pv = nut->boundary[pi]->value();
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    cm.push_back(calc ? 1 : 0);
                    // ...and its complement, because deviceSelectFixedFlux copies where the mask is ZERO.
                    cs.push_back(calc ? 0 : 1);
                    // 0 marks "take nut's own read value here" -- the sense deviceSelectFixedFlux uses.
                    fx.push_back(nutFixed ? 0 : 1);
                    nb.push_back(pv[i]);
                }
            }
            if (hasNutCalc_) { nutCalcMask_.copyFrom(cm); nutCalcSel_.copyFrom(cs); }
            if (hasNutFixed_) nutFixedMask_.copyFrom(fx);
            nutBndFile_.copyFrom(nb);
            // Empty buffers mean the scalars each wrapper is handed (NutWallFaceCoeffs): keCoeffs' Cmu, kappa and E with
            // their yPlusLam in deviceBoundaryNut, deviceBoundaryNutU and deviceBoundaryNutBlended (n 4), saCoeffs' kappa
            // and E in deviceBoundaryNutSpalding. When every face's own values ARE those scalars the buffers change no
            // kernel's input, and five of them on every boundary face cost 80 MiB on a 1M-cell 2-D pitzDaily, whose
            // empty faces are boundary faces too. Kept as soon as one face differs, so a patch's own value still reaches it
            WallFunctionCoeffs modelWc;
            modelWc.Cmu = ctl_.keCoeffs.Cmu;
            modelWc.kappa = ctl_.keCoeffs.kappa;
            modelWc.E = ctl_.keCoeffs.E;
            const scalar modelCmu25 = std::pow(modelWc.Cmu, 0.25);
            const scalar modelYpl = modelWc.yPlusLam();
            bool facesAreModel = ctl_.saCoeffs.kappa == modelWc.kappa && ctl_.saCoeffs.E == modelWc.E;
            for (std::size_t i = 0; facesAreModel && i < fCmu25.size(); ++i)
            {
                facesAreModel = fCmu25[i] == modelCmu25
                                && fKappa[i] == modelWc.kappa
                                && fE[i] == modelWc.E
                                && fYpl[i] == modelYpl
                                && fN[i] == scalar(4);
            }
            static const bool faceCoAlwaysFilled = std::getenv("BRAE_CONTROL_NUT_FACE_COEFFS_ALWAYS") != nullptr;
            if (!fCmu25.empty() && (!facesAreModel || faceCoAlwaysFilled))
            {
                nutFaceCo_.Cmu25.copyFrom(fCmu25);
                nutFaceCo_.kappa.copyFrom(fKappa);
                nutFaceCo_.E.copyFrom(fE);
                nutFaceCo_.yPlusLam.copyFrom(fYpl);
                nutFaceCo_.blendedN.copyFrom(fN);
            }
            if (anyLawFace)
            {
                nutLawFace_.copyFrom(lawFaces);
            }
            // each face's own z0 in the k-based wall nut (deviceBoundaryNut), where the driver had one z0 for every
            // atmNutkWallFunction wall and refused a nonuniform or table one
            if (anyAtmNutkFace)
            {
                atmNutkZ0Bnd_.copyFrom(atmZ0Bnd);
                ctl_.atmNutk.z0Bnd = atmNutkZ0Bnd_.data();
            }
            // nutkRoughWallFunction's faces (selectNutWall chose it for the walls): each face's index among the boundary
            // faces, its patch's wall coefficients and its own Ks and Cs (applyNutkRoughWall)
            if (ctl_.nutWall == NutWall::NutkRough)
            {
                std::vector<label> face;
                std::vector<NutkRoughFaceCase> co;
                for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                {
                    if (isCoupledInterfaceType(fvp[pi].type) || !nutWallPatch(pi))
                    {
                        continue;
                    }
                    const fvPatchField<scalar>& pf = *nut->boundary[pi];
                    const std::vector<scalar>* Ks = pf.nutkRoughKs();
                    const std::vector<scalar>* Cs = pf.nutkRoughCs();
                    if (!Ks || !Cs)
                    {
                        throw std::runtime_error("brae: nutkRoughWallFunction on the walls, and wall patch " + fvp[pi].name
                                                 + " carries another nut condition.");
                    }
                    const WallFunctionCoeffs& wc = pf.wallCoeffs();
                    for (label i = 0; i < fvp[pi].size; ++i)
                    {
                        NutkRoughFaceCase c;
                        c.Cmu25 = std::sqrt(std::sqrt(wc.Cmu));
                        c.kappa = wc.kappa;
                        c.E = wc.E;
                        c.Ks = (*Ks)[i];
                        c.Cs = (*Cs)[i];
                        face.push_back(patchStart_[pi] + i);
                        co.push_back(c);
                    }
                }
                nutkRoughFace_.copyFrom(face);
                nutkRoughCo_.copyFrom(co);
            }
            // nut's own condition on each face of a patch that is not a wall, for nonWallNutPatches. The reader has refused
            // every other type there by name (turbulence_setup.cuh, guardNonWallNut) and a nut wall function there
            // (guardWallFn), as OpenFOAM's nutWallFunctionFvPatchScalarField::checkType does. A wall's faces stay with its
            // wall function
            std::vector<label> kind;
            std::vector<scalar> ref;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                const fvPatchField<scalar>* pf = nut->boundary[pi].get();
                label kd = NutPatchUntouched;
                std::vector<scalar> rv = pf->value();
                if (!nutWallPatch(pi))
                {
                    if (dynamic_cast<const TurbulentInletPatchField<scalar>*>(pf))
                    {
                        kd = NutPatchUntouched;
                    }
                    else if (dynamic_cast<const OutletInletPatchField<scalar>*>(pf))
                    {
                        kd = NutPatchOutletInlet;
                        rv = pf->refValues();
                    }
                    else if (dynamic_cast<const InletOutletPatchField<scalar>*>(pf))   // inletOutlet and freestream
                    {
                        kd = NutPatchInletOutlet;
                        rv = pf->refValues();
                    }
                    else if (pf->bcCategory() == 1)
                    {
                        kd = NutPatchFixed;
                    }
                    else if (dynamic_cast<const CalculatedPatchField<scalar>*>(pf))
                    {
                        kd = NutPatchCalculated;
                    }
                    else if (dynamic_cast<const ZeroGradientPatchField<scalar>*>(pf)
                             || dynamic_cast<const SymmetryPlanePatchField<scalar>*>(pf)
                             || dynamic_cast<const WedgePatchField<scalar>*>(pf)
                             || dynamic_cast<const EmptyPatchField<scalar>*>(pf))
                    {
                        kd = NutPatchCell;
                    }
                }
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    kind.push_back(kd);
                    ref.push_back(static_cast<std::size_t>(i) < rv.size() ? rv[i] : scalar(0));
                }
            }
            nutPatchKind_.copyFrom(kind);
            nutPatchRef_.copyFrom(ref);
            spaldingControls_ = spaldingFaceControls(*nut, fvp);
        }
        {
            // Wall-face -> boundary-face index. buildDeviceWallData walks fvp keeping the TURBULENCE WALL
            // patches (isTurbWallPatch: type=="wall" AND named by the epsilon/omega BC); DeviceBoundary
            // walks the same fvp skipping cyclic/cyclicAMI (a wall is neither), so the wall faces are a
            // subsequence of the boundary faces and this map is just the running count. The two MUST use
            // the same predicate or the map silently points at the wrong faces.
            std::vector<label> wfb;
            label bi = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                for (label i = 0; i < fvp[pi].size; ++i, ++bi)
                    if (isTurbWallPatch(fvp, pi, ctl_.turbWallPatch)) wfb.push_back(bi);
            }
            if (!wfb.empty()) wfBndIdx_.copyFrom(wfb);
        }
        // all-extrapolated boundary -> gathers a cell field to boundary faces (nuEff_bnd = adjacent cell value)
        {
            std::vector<label> ty, fc;
            std::vector<scalar> ref, dc, ms;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    ty.push_back(0);
                    fc.push_back(fvp[pi].faceCells[i]);
                    ref.push_back(0.0);
                    dc.push_back(fvp[pi].deltaCoeffs[i]);
                    ms.push_back(g.magSf()[fvp[pi].start + i]);
                }
            }
            dbExtrap_.n = (int)ty.size();
            dbExtrap_.bcType.copyFrom(ty);
            dbExtrap_.refValue.copyFrom(ref);
            dbExtrap_.deltaCoeffs.copyFrom(dc);
            dbExtrap_.magSf.copyFrom(ms);
            dbExtrap_.faceCell.copyFrom(fc);
            dbExtrap_.valueFraction.copyFrom(std::vector<scalar>(ty.size(), 0.0));
            dbExtrap_.mixedMask.copyFrom(std::vector<label>(ty.size(), 0));
        }
