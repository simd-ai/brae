// nut's and nuEff's patch values: the wall functions, calculated nut, the held boundary
// In place in device_simple_foam.cu, at namespace scope.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
    // nuEff at the boundary faces from the current fields, and the boundary nut with it (nutBndAll_, dnutBndWall_): moved here
    // unchanged from solveMomentumPredictor, which calls it at the start of every assembly, so that the step can make the same
    // values again after its turbulence correction (refreshNutBoundary), as the multi-GPU driver's transient step does
    void DeviceSimpleSolver::boundaryNuEff(
        const DeviceBuffer<scalar>& nuEff,
        DeviceBuffer<scalar>& nuEffBnd)
    {
        // nuEff at boundary FACES: turbulent uses the TRUE wall nut (nutkWallFunction), not the cell value, so the
        // wall shear matches OpenFOAM; laminar/non-wall faces use the adjacent cell value.
        // Boundary turbulent viscosity into muEff_b. OF: mut(patchi) = rho.boundaryField()[patchi]*nut(patchi),
        // so the wall nut -- which every wall function returns KINEMATIC -- is rho_b-weighted here, exactly as
        // the cell value is above. Incompressible keeps the plain sum.
        auto addWallNutToMuEff =
            [&](const DeviceBuffer<scalar>& nutB,
                DeviceBuffer<scalar>& muEffB)
            {
                deviceCopy(nutBndAll_, nutB);   // same nut: alphat_b (compressible) + DkEff/DepsEff(patchi)
                if (!compressible_)
                {
                    deviceAxpy(1.0, nutB, muEffB);
                    return;
                }
                DeviceBuffer<scalar> mutB;
                deviceHadamard(mutB, turbulenceRhoBnd(), nutB);
                deviceAxpy(1.0, mutB, muEffB);
            };

        if (ctl_.turbulent && ctl_.les)
        {
            // pure LES Smagorinsky: NO k-based wall function (there is no k field). Honour a velocity-based nut wall
            // function (nutUSpaldingWallFunction) if the 0/nut BC selects it; otherwise extrapolate the cell nuEff
            // (nu+nut) to the boundary (calculated/zeroGradient/fixedValue nut -> adjacent-cell sub-grid nut), exactly
            // as the laminar path does.
            // ...and every other patch by its nut type, as the RAS closures do (nonWallNutPatches): a `calculated` one
            // holds the model's expression, ~1e-35 (lesNutCalcB_), so its nuEff is nu. Extrapolating the cells' nuEff there
            // put nu + nut_P on LES/vortexShed's fixed-value inlet under Smagorinsky, 2.4e-05 off OpenFOAM by step 3
            // (Arrhenius 5899516). CONTROL BRAE_CONTROL_LES_PATCH_NUT_EXTRAPOLATED=1: the cells' nuEff on every patch
            // but the Spalding wall, as before.
            static const bool lesExtrapolated = std::getenv("BRAE_CONTROL_LES_PATCH_NUT_EXTRAPOLATED") != nullptr;
            if (ctl_.nutWall == NutWall::Spalding)
            {
                deviceCopy(nuEffBnd, nuBndConst_);
                // The first Newton starts from the patch's nut as read (nutUSpaldingWallFunction calcUTau: `nutw = *this`),
                // as the RAS branch's does. It started from zero: under the case's default tolerance 0.01 that stops at
                // another uTau, U 4.6e-08 off OpenFOAM at LES/vortexShed's first step where starting both from zero gives
                // 3.3e-08 (Arrhenius 5904933). Seeded here rather than by passing the file to the kernel, which would also
                // put the file's nut on the non-wall faces the control below reads. CONTROL BRAE_CONTROL_WALL_NUT_ZERO_SEED=1.
                static const bool zeroSeed = std::getenv("BRAE_CONTROL_WALL_NUT_ZERO_SEED") != nullptr;
                if (dnutBndWall_.size() != nuBndConst_.size() && nutBndFile_.size() == nuBndConst_.size() && !zeroSeed)
                {
                    deviceCopy(dnutBndWall_, nutBndFile_);
                }
                deviceBoundaryNutSpalding(dbU_, bndIsWall_, bndY_, Uk_[0], Uk_[1], Uk_[2], dnut_, ctl_.nu, ctl_.saCoeffs, dnutBndWall_, spaldingControls_,
                                          compressible_ ? &nuWallBnd_ : nullptr,
                                          nullptr,
                                          &nutFaceCo_);
                if (lesExtrapolated)
                {
                    deviceAxpy(1.0, dnutBndWall_, nuEffBnd);
                }
                else
                {
                    DeviceBuffer<scalar> nutB;
                    deviceCopy(nutB, dnutBndWall_);
                    nonWallNutPatches(nutB, /*calculatedDone=*/false);
                    deviceAxpy(1.0, nutB, nuEffBnd);
                    deviceCopy(nutBndAll_, nutB);
                }
            }
            else if (lesExtrapolated)
            {
                deviceBCValue(dbExtrap_, nuEff, nuEffBnd);
            }
            else
            {
                DeviceBuffer<scalar> nutB;
                deviceBCValue(dbExtrap_, dnut_, nutB);
                nonWallNutPatches(nutB, /*calculatedDone=*/false);
                deviceCopy(nuEffBnd, nuBndConst_);
                deviceAxpy(1.0, nutB, nuEffBnd);
                deviceCopy(nutBndAll_, nutB);
            }
        }
        else if (ctl_.turbulent)
        {
            deviceCopy(nuEffBnd, nuBndConst_);
            // Wall nut chosen by the 0/nut BC TYPE (ctl_.nutWall), matching OpenFOAM, NOT the model.
            if (ctl_.sa && ctl_.nutWall == NutWall::LowRe)
            {
                // nutLowReWallFunction on SA: calcNut() returns Zero UNCONDITIONALLY on every model
                // (nutLowReWallFunctionFvPatchScalarField.C:38-42), so the wall faces carry NO
                // turbulent viscosity and the wall shear is molecular -- the low-Re treatment
                // bump2D:SpalartAllmaras asks for. This branch used to be unreachable: the `ctl_.sa ||`
                // hard-force below ran Spalding's Newton uTau under this BC's name (audit finding #15).
                // The SA `calculated` patches still carry nuTilda_b*fv1(chi_b), the same rescue as the
                // Spalding branch runs.
                const std::size_t nb = bndIsWall_.size();
                if (dnutBndWall_.size() != nb) dnutBndWall_.resize(nb);
                cudaCheck(cudaMemsetAsync(dnutBndWall_.data(), 0, nb * sizeof(scalar),
                                          cudaStreamPerThread), "sa lowRe wall nut");
                if (hasNutCalc_)
                {
                    DeviceBuffer<scalar> ntB, saNutB;
                    deviceBCValue(dbK_, dk_, ntB);            // nuTilda's own patch values (dk_ is nuTilda for SA)
                    deviceNutSABoundary(ntB, compressible_ ? &nuWallBnd_ : nullptr,
                                        ctl_.nu, ctl_.saCoeffs.Cv1, saNutB);
                    deviceSelectFixedFlux(nutCalcSel_, saNutB, dnutBndWall_);
                }
                nonWallNutPatches(dnutBndWall_, true);
                addWallNutToMuEff(dnutBndWall_, nuEffBnd);
            }
            else if (ctl_.sa || ctl_.nutWall == NutWall::Spalding)   // nutUSpaldingWallFunction (velocity-based Newton uTau): SA when the BC selects it (or names none), or the BC on any model
            {
                // nu_w per face, turbulenceModel::nu(patchi) = mu_b/rho_b (nutUSpaldingWallFunctionFvPatchScalarField.C:55, :129),
                // as the LES branch above and the nutU and nutUBlended branches below pass it. It was null here, so a
                // compressible case ran Spalding's law on ctl_.nu: rhoSimpleFoam's nutUSpaldingWallFunction row 2.169e-02
                // (k top) off OpenFOAM (Arrhenius 6727374).
                deviceBoundaryNutSpalding(dbU_, bndIsWall_, bndY_, Uk_[0], Uk_[1], Uk_[2], dnut_, ctl_.nu, ctl_.saCoeffs, dnutBndWall_, spaldingControls_,
                                          compressible_ ? &nuWallBnd_ : nullptr, nutBndFile_.size() ? &nutBndFile_ : nullptr,
                                          &nutFaceCo_);
                // SPALART-ALLMARAS: the `calculated` patches carry nuTilda_b*fv1(chi_b), which is what OF's
                // correctNut leaves there -- `nut_ = nuTilda_*fv1` is a GeometricField assignment, so the
                // patch value comes from nuTilda's PATCH value. brae had no SA branch here at all (the
                // guard on the kEpsilon path reads `!ctl_.sa`), so those faces kept whatever 0/nut held.
                //
                // That is not a small error when 0/nut is a placeholder. On pimpleFoam/LES/vortexShed
                // `internalField uniform 1.0e-05` with nu = 1e-05, while the physical value is
                // nuTilda*fv1 = 1e-05*2.786e-03 = 2.79e-08 -- 360x smaller. brae's boundary nuEff came out
                // 2.000e-05 against OpenFOAM's 1.0028e-05, so every non-wall patch's momentum
                // internalCoeffs was 2x: predicted 1.9944, measured 1.9944 against the OF stage oracle.
                // Same defect class as the 704x `fixedValue` inlet above, one turbulence model along.
                if (hasNutCalc_ && ctl_.sa)
                {
                    DeviceBuffer<scalar> ntB, saNutB;
                    deviceBCValue(dbK_, dk_, ntB);            // nuTilda's own patch values (dk_ is nuTilda for SA)
                    deviceNutSABoundary(ntB, compressible_ ? &nuWallBnd_ : nullptr,
                                        ctl_.nu, ctl_.saCoeffs.Cv1, saNutB);
                    deviceSelectFixedFlux(nutCalcSel_, saNutB, dnutBndWall_);   // calc faces only; wall faces keep Spalding
                }
                nonWallNutPatches(dnutBndWall_, ctl_.sa);
                addWallNutToMuEff(dnutBndWall_, nuEffBnd);
            }
            else if (ctl_.nutWall == NutWall::NutU)   // nutUWallFunction (log-law yPlus, stepwise blend)
            {
                deviceBoundaryNutU(dbU_, bndIsWall_, bndY_, Uk_[0], Uk_[1], Uk_[2], dnut_, ctl_.nu,
                                   ctl_.keCoeffs.kappa, ctl_.keCoeffs.E, dnutBndWall_,
                                   compressible_ ? &nuWallBnd_ : nullptr,
                                   nutBndFile_.size() ? &nutBndFile_ : nullptr,
                                   ctl_.nutBlend,
                                   &nutFaceCo_);
                nonWallNutPatches(dnutBndWall_, false);
                addWallNutToMuEff(dnutBndWall_, nuEffBnd);
            }
            else if (ctl_.nutWall == NutWall::Blended)   // nutUBlendedWallFunction (velocity-based binomial n=4 blend) on kEps/kOmegaSST
            {
                deviceBoundaryNutBlended(dbU_, bndIsWall_, bndY_, Uk_[0], Uk_[1], Uk_[2], dnut_, ctl_.nu, ctl_.keCoeffs.kappa, ctl_.keCoeffs.E, dnutBndWall_,
                                         compressible_ ? &nuWallBnd_ : nullptr,
                                         nutBndFile_.size() ? &nutBndFile_ : nullptr,
                                         &nutFaceCo_);
                nonWallNutPatches(dnutBndWall_, false);
                addWallNutToMuEff(dnutBndWall_, nuEffBnd);
            }
            else if (ctl_.nutWall == NutWall::Tabulated)
            {
                // nutTabulatedWallFunction: u+ from the walls' table at Re = |U_p - U_w| y/nu_w
                // (nutUTabulatedWallFunctionFvPatchScalarField.C:37-86), computed where the other velocity laws are
                if (nutTableData_.size() != ctl_.nutTableData.size())
                {
                    nutTableData_.copyFrom(ctl_.nutTableData);
                }
                // CONTROL BRAE_CONTROL_NUT_TABULATED_SHIFTED=1: the table's abscissa one interval late (x0 + dx), so u+ is
                // read one interval early -- deliberately wrong. (Reading it without its log10 switch, the row's own wrong
                // form, sends Re past the table's top, which brae refuses: see uPlusTableValue.)
                static const bool tableShifted = std::getenv("BRAE_CONTROL_NUT_TABULATED_SHIFTED") != nullptr;
                UPlusTableCase table = ctl_.nutTable;
                if (tableShifted)
                {
                    static bool said = false;
                    if (!said)
                    {
                        std::printf("  *** CONTROL MODE: nutTabulatedWallFunction reads its table one interval early. This "
                                    "run is deliberately wrong. ***\n");
                        said = true;
                    }
                    table.x0 = table.x0 + table.dx;
                }
                deviceBoundaryNutTabulated(dbU_,
                                           bndIsWall_,
                                           bndY_,
                                           Uk_[0],
                                           Uk_[1],
                                           Uk_[2],
                                           dnut_,
                                           ctl_.nu,
                                           table,
                                           nutTableData_,
                                           ctl_.nutTableName,
                                           dnutBndWall_,
                                           compressible_ ? &nuWallBnd_ : nullptr,
                                           nutBndFile_.size() ? &nutBndFile_ : nullptr);
                nonWallNutPatches(dnutBndWall_, false);
                addWallNutToMuEff(dnutBndWall_, nuEffBnd);
            }
            else if (ctl_.nutWall == NutWall::NutURough || ctl_.nutWall == NutWall::AtmNut
                     || ctl_.nutWall == NutWall::AtmNutU)
            {
                // nutURoughWallFunction / atmNutWallFunction / atmNutUWallFunction: each a velocity law of the patch's
                // own entries (ctl_.nutLaw, selectNutWall), computed where the other wall nuts are, from the same U and k
                // (nutURoughWallFunctionFvPatchScalarField.C:38-80, atmNutWallFunctionFvPatchScalarField.C:88-109,
                // atmNutUWallFunctionFvPatchScalarField.C:57-96)
                deviceBoundaryNutLaw(dbU_,
                                     bndIsWall_,
                                     bndY_,
                                     Uk_[0],
                                     Uk_[1],
                                     Uk_[2],
                                     dk_,
                                     dnut_,
                                     ctl_.nu,
                                     ctl_.nutLaw,
                                     dnutBndWall_,
                                     compressible_ ? &nuWallBnd_ : nullptr,
                                     nutBndFile_.size() ? &nutBndFile_ : nullptr,
                                     nutLawFace_.size() ? &nutLawFace_ : nullptr);
                nonWallNutPatches(dnutBndWall_, false);
                addWallNutToMuEff(dnutBndWall_, nuEffBnd);
            }
            else   // k-based wall nut: nutkWallFunction (smooth), or atmNutkWallFunction (rough) on its walls (ctl_.atmNutk)
            {
                DeviceBuffer<scalar> nutBnd;
                // kEpsilon only: the 'calculated' nut patches carry Cmu*k_b^2/eps_b. The SST's nut has a
                // different expression (a1*k/max(a1*omega, b1*F2*sqrt(S2))) that needs boundary F2 and S2,
                // so it keeps the extrapolated value until that is measured and built.
                DeviceBuffer<scalar> kB, eB;
                const bool keNut = hasNutCalc_ && !ctl_.sst && !ctl_.sa && !ctl_.keCoeffs.realizable;
                if (keNut) { deviceBCValue(dbK_, dk_, kB); deviceBCValue(dbEps_, de_, eB); }
                deviceBoundaryNut(dbU_.comp[0], bndIsWall_, bndY_, dk_, dnut_, ctl_.nu, nutBnd, ctl_.keCoeffs, ctl_.atmNutk,
                                  compressible_ ? &nuWallBnd_ : nullptr,
                                  keNut ? &nutCalcMask_ : nullptr,
                                  keNut ? &kB : nullptr,
                                  keNut ? &eB : nullptr,
                                  ctl_.nutBlend,
                                  &nutFaceCo_);
                // SST: the 'calculated' patches carry a1*k_b/max(a1*om_b, b1*F2_b*sqrt(S2_b)) -- a different
                // expression from kEpsilon's, needing boundary F2 and S2. Overwrites those faces only.
                if (hasNutCalc_ && ctl_.sst)
                    sstCalculatedNut(nutBnd);
                // realizableKE: the 'calculated' patches carry rCmu*k_b^2/eps_b, rCmu from the patch's own grad(U), k and
                // epsilon (realizableKE.C:46-71, 83: correctNut's nut_ assignment is field arithmetic). They were left at the
                // cell's value: MEASURED on validation/pitzDailyRKE, nut on the inlet 2.2 from OpenFOAM's after two iterations
                // with the cells' nut fixed (Arrhenius 6099961). CONTROL BRAE_CONTROL_REALIZABLE_CALC_NUT_CELL=1: as before.
                static const bool rkeCalcNutCell = std::getenv("BRAE_CONTROL_REALIZABLE_CALC_NUT_CELL") != nullptr;
                if (hasNutCalc_ && !ctl_.sst && !ctl_.sa && ctl_.keCoeffs.realizable && !rkeCalcNutCell)
                {
                    const DeviceMesh& dmR = dm_;
                    DeviceBuffer<scalar> kBr, eBr, gradUr;
                    deviceBCValue(dbK_, dk_, kBr);
                    deviceBCValue(dbEps_, de_, eBr);
                    deviceGradU(dmR, dbU_, Uk_[0], Uk_[1], Uk_[2], gradUr,
                                hasAMI_ ? &ami_ : nullptr, hasCyclic_ ? &cyc_ : nullptr, nullptr, ctl_.gradULeastSq);
                    if (ctl_.gradULimitK > 0.0)
                    {
                        deviceCellLimitGradU(dmR, dbU_, Uk_[0], Uk_[1], Uk_[2], gradUr, ctl_.gradULimitK,
                                             hasCyclic_ ? &cyc_ : nullptr, hasAMI_ ? &ami_ : nullptr);
                    }
                    // a fluxCorrectedVelocity face's snGrad is zero, as in sstCalculatedNut
                    DeviceBuffer<scalar> fcUb[3];
                    const DeviceBuffer<scalar>* fcRead[3] = {&fcUb[0], &fcUb[1], &fcUb[2]};
                    if (hasFluxCorrectedU_)
                    {
                        fluxCorrectedSnGradValuesU(fcUb);
                    }
                    deviceRealizableNutBoundary(dbU_, kBr, eBr, gradUr, nC_, Uk_[0], Uk_[1], Uk_[2], nutCalcMask_,
                                                ctl_.keCoeffs.A0, nutBnd, hasFluxCorrectedU_ ? fcRead : nullptr);
                }
                // nutLowReWallFunction: calcNut() is Zero UNCONDITIONALLY
                // (nutLowReWallFunctionFvPatchScalarField.C:38-42 is the whole function). It differs from
                // the k-based branch ONLY in the wall value, so the branch above runs in full -- the
                // 'calculated' faces, the SST expression, all of it -- and the WALL faces alone are then
                // zeroed. Writing zeros over the entire boundary array instead cost bump2D:kOmegaSST
                // U 1.781e-03 against a 1.5e-03 bound and nut 2.444e-01 against 2.2e-01, because it
                // destroyed the calculated inlet/outlet values this branch had just computed.
                if (ctl_.nutWall == NutWall::LowRe && bndIsWall_.size() == nutBnd.size())
                {
                    DeviceBuffer<scalar> keep;
                    deviceCopy(keep, nutBnd);
                    cudaCheck(cudaMemsetAsync(nutBnd.data(), 0,
                                              nutBnd.size() * sizeof(scalar), cudaStreamPerThread),
                              "nutLowRe wall nut");
                    // writes `keep` where the mask is 0, i.e. every NON-wall face keeps what the branch
                    // above computed; wall faces stay at the zero OpenFOAM gives them.
                    deviceSelectFixedFlux(bndIsWall_, keep, nutBnd);
                }
                if (ctl_.nutWall == NutWall::NutkRough)
                {
                    applyNutkRoughWall(nutBnd);
                }
                // ...then pin the faces whose nut BC fixes a value to that value. Last, so it overrides
                // whatever the wall/calculated evaluation left there.
                if (hasNutFixed_ && nutBndFile_.size() == nutBnd.size())
                    deviceSelectFixedFlux(nutFixedMask_, nutBndFile_, nutBnd);
                // the calculated faces are made above (kEpsilon, kOmegaSST and realizableKE each by its own expression)
                nonWallNutPatches(nutBnd, true);
                deviceCopy(dnutBndWall_, nutBnd);   // materialised: gpuSimpleFoam reads it for wallForces
                addWallNutToMuEff(nutBnd, nuEffBnd);
            }
        }
        else if (compressible_ && ctl_.gnPowerLaw)
            // generalizedNewtonian: OF's nuEff(patchi) is nu_.boundaryField()[patchi] -- the SAME
            // strain-rate viscosity as the interior, NOT the molecular mu. Taking mu_b = thermo mu here put
            // 1100x too little viscosity on every wall face (interior 0.9945 Pa.s vs thermo 8.9e-4), and the
            // wall shear is where a duct's entire pressure drop comes from: the profile came out flat
            // (U min 1.26 against OF's 0.031), the pressure drop 5x low, and the dissipation heating with it.
            // The face value is the adjacent cell's, as the incompressible laminar branch below does.
            deviceBCValue(dbExtrap_, nuEff, nuEffBnd);
        else if (compressible_)
            deviceCopy(nuEffBnd, muBnd_);   // laminar compressible: mu_b = Sutherland(T_b), OF transport_.mu(patchi)
        else
            deviceBCValue(dbExtrap_, nuEff, nuEffBnd);   // laminar: adjacent-cell value
    }

    // kOmegaSST's correctNut on its calculated patches, a1 k_b/max(a1 omega_b, b1 F2_b sqrt(S2_b)) (kOmegaSSTBase.C:123): written
    // on the faces nutCalcMask_ marks, the rest of nutBnd as it was
    void DeviceSimpleSolver::sstCalculatedNut(DeviceBuffer<scalar>& nutBnd)
    {
        const DeviceMesh& dm = dm_;
        DeviceBuffer<scalar> kBs, omBs, gradUs;
        deviceBCValue(dbK_, dk_, kBs);
        deviceBCValue(dbEps_, de_, omBs);
        // Before the first momentum assembly (pimpleFoam's validateNutBoundary) this is validate()'s correctNut, whose
        // fvc::grad(U) and snGrad read U's patch values as read (UbRead_, as validateTurbulence's internal half does):
        // an inletOutlet face's stored value, where the construction seed is inletValue, and a
        // pressureInletOutletVelocity face's, where the seed is the cell's. UbRead_ is cleared at that assembly, so
        // every later call evaluates as before. MEASURED (Arrhenius 6230287), with the seed:
        // pimple_des_step_vs_openfoam's kOmegaSST arms 4.7e-04 off OpenFOAM, pimple_tjunction_sst_vs_openfoam's
        // restart 4.9e-06 off its continuous run. CONTROL BRAE_CONTROL_SST_PATCH_NUT_U_SEED=1: the seed, as before
        static const bool uSeed = std::getenv("BRAE_CONTROL_SST_PATCH_NUT_U_SEED") != nullptr;
        const DeviceBuffer<scalar>* read[3] = {&UbRead_[0], &UbRead_[1], &UbRead_[2]};
        const DeviceBuffer<scalar>* const* asRead = (UbRead_[0].size() && !uSeed) ? read : nullptr;
        deviceGradU(dm, dbU_, Uk_[0], Uk_[1], Uk_[2], gradUs,
                    hasAMI_ ? &ami_ : nullptr, hasCyclic_ ? &cyc_ : nullptr, asRead, ctl_.gradULeastSq);
        // correctNut's S2 on these faces is the model's own fvc::grad(U), so gradSchemes grad(U) here too
        // (kOmegaSSTBase.C correct(), then the patch half of nut_'s assignment). MEASURED: nuEff 4.7e-02 off
        // on a slip patch beside a wall with cellLimited (JUPITER job 2641827), and exact without it.
        static const bool sstNutUnlimited = std::getenv("BRAE_CONTROL_SST_NUT_UNLIMITED") != nullptr;
        if (ctl_.gradULimitK > 0.0 && !sstNutUnlimited)
            deviceCellLimitGradU(dm, dbU_, Uk_[0], Uk_[1], Uk_[2], gradUs, ctl_.gradULimitK,
                                 hasCyclic_ ? &cyc_ : nullptr, hasAMI_ ? &ami_ : nullptr, asRead);
        // the patch snGrad from the constructor's coefficients while U's values are as read (UbReadSn_, set beside UbRead_)
        const DeviceBuffer<scalar>* readSn[3] = {&UbReadSn_[0], &UbReadSn_[1], &UbReadSn_[2]};
        const DeviceBuffer<scalar>* const* asReadSn = (asRead && UbReadSn_[0].size()) ? readSn : asRead;
        // ...and a fluxCorrectedVelocity face's snGrad is zeroGradient's zero (zeroGradientFvPatchField.H:136-139, which
        // fluxCorrectedVelocityFvPatchVectorField.H does not override), where (U_b - U_c)*deltaCoeffs would read the flux's
        // normal component (gaussGrad::correctBoundaryConditions takes the patch's snGrad()). MEASURED with it
        // read: U 1.7e-05 (simpleFoam), 2.2e-08 (pimpleFoam), 3.5e-05 (rhoSimpleFoam) from OpenFOAM at step 20 in the inlet
        // cells, through nut on the inlet (bc rows, Arrhenius 6794041)
        DeviceBuffer<scalar> fcUb[3];
        const DeviceBuffer<scalar>* fcRead[3] = {&fcUb[0], &fcUb[1], &fcUb[2]};
        if (hasFluxCorrectedU_ && !asReadSn)
        {
            fluxCorrectedSnGradValuesU(fcUb);
            asReadSn = fcRead;
        }
        deviceSSTNutBoundary(dbU_, kBs, omBs, y_,   // CELL wall distance (bndY_ is 0 off-wall)
                             compressible_ ? &nuWallBnd_ : nullptr, ctl_.nu,
                             gradUs, nC_, Uk_[0], Uk_[1], Uk_[2],
                             nutCalcMask_, ctl_.ksstCoeffs, dnut_, nutBnd, asReadSn);
    }

    // correctNut's nut_.correctBoundaryConditions() on the faces of every patch that is not a wall: each face takes what its
    // own nut condition evaluates (deviceNutPatchEvaluate; the kinds were read at set-up). boundaryNuEff's wall-function
    // branch has made the wall faces, and a calculated patch's faces when calculatedDone; it left the others at the file's
    // value (under the velocity-based wall functions), at zero (SpalartAllmaras under nutLowReWallFunction) or at the cell's
    // value (the k-based one, an inletOutlet's inflow faces included). The inletOutlet family switches on phiBnd_ as it stands:
    // the last corrector's flux after the turbulence correction (refreshNutBoundary), as correctNut's own evaluate does.
    // realizableKE's calculated faces are the branch's own too (deviceRealizableNutBoundary).
    // MEASURED (pimpleFoam/RAS/TJunction, every entry against OpenFOAM v2412 serial at steps 1-3, Arrhenius 5845340, before):
    // kEpsilon under nutkWallFunction with an inletOutlet outlet 9.0e-01 (nut), under nutUSpaldingWallFunction 1.0 (the
    // calculated inlet held at the file's 0), kOmegaSST the same 9.2e-01 and 1.0, SpalartAllmaras with a zeroGradient outlet
    // 2.3e-04 (U). CONTROL BRAE_CONTROL_NUT_PATCH_TYPES_IGNORED=1: the faces as the branch left them, as before
    void DeviceSimpleSolver::nonWallNutPatches(DeviceBuffer<scalar>& nutBnd, bool calculatedDone)
    {
        static const bool ignored = std::getenv("BRAE_CONTROL_NUT_PATCH_TYPES_IGNORED") != nullptr;
        if (ignored || !nutPatchKind_.size()) return;
        DeviceBuffer<scalar> calc;
        bool haveCalc = false;
        if (hasNutCalc_ && !calculatedDone)
        {
            if (ctl_.les)
            {
                if (lesNutCalcB_.size())
                {
                    deviceCopy(calc, lesNutCalcB_);
                    haveCalc = true;
                }
            }
            else if (ctl_.sa)
            {
                DeviceBuffer<scalar> ntB;
                deviceBCValue(dbK_, dk_, ntB);   // nuTilda's own patch values (dk_ is nuTilda for SA)
                deviceNutSABoundary(ntB, compressible_ ? &nuWallBnd_ : nullptr, ctl_.nu, ctl_.saCoeffs.Cv1, calc);
                haveCalc = true;
            }
            else if (ctl_.sst)
            {
                deviceCopy(calc, nutBnd);
                sstCalculatedNut(calc);
                haveCalc = true;
            }
            else if (!ctl_.keCoeffs.realizable)
            {
                DeviceBuffer<scalar> kB, eB;
                deviceBCValue(dbK_, dk_, kB);
                deviceBCValue(dbEps_, de_, eB);
                deviceNutKEpsilonBoundary(kB, eB, ctl_.keCoeffs.Cmu, dbU_.comp[0].faceCell, dnut_, calc);
                haveCalc = true;
            }
        }
        deviceNutPatchEvaluate(nutPatchKind_, nutPatchRef_, dbU_.comp[0].faceCell, phiBnd_, dnut_,
                               haveCalc ? &calc : nullptr, nutBnd);
    }

    // correctNut's boundary half (kOmegaSST.C correctNut -> nut_.correctBoundaryConditions(), and every closure's): the patch nut
    // of the fields the closure just solved, which is what OpenFOAM writes and what its next momentum assembly reads. This
    // driver kept the patch nut its momentum assembly had made from the fields before the closure, so the written patches were
    // one correction behind: on snappyHexMesh's Ahmed body brae's iteration n was OpenFOAM's n - 1 to 5e-17, on all five patches
    // (outlet 3.3e-2 from OpenFOAM's n; Arrhenius jobs 5042510, 5042627). Nothing read them within a run: the next assembly
    // makes these same values again before any reader. The next assembly takes these (nuEffBndHeld_) in place of making them
    // again: the same inputs (no field moves between the closure and that assembly), and the same number of evaluations, which
    // the iterative wall functions (nutUSpalding, nutU, nutUBlended start their Newton from the last value) need to stay byte
    // for byte what they were. Incompressible only: a compressible step's rho_b moves between the two. CONTROL
    // BRAE_CONTROL_NUT_BOUNDARY_LAG=1: the assembly's, as before
    // Each epsilonWallFunction patch's own Cmu, kappa and E onto the wall data's per-face arrays, which the epsilon wall
    // function (deviceWallEpsG0) reads for epsilon0 and G0 in place of the model's (epsilonWallFunctionFvPatchScalarField.C
    // :192-195). Called after every buildDeviceWallData, which leaves those arrays empty.
    // CONTROL BRAE_CONTROL_EPS_WALL_COEFFS_MODEL=1: the model-wide values on every wall, as before. WRONG where a patch
    // writes its own.
    void DeviceSimpleSolver::applyEpsilonWallCoeffs()
    {
        // atmEpsilonWallFunction / atmOmegaWallFunction on the wall faces (their z0), whichever closure the case runs.
        // CONTROL BRAE_CONTROL_ATM_WALL_SMOOTH=1: none, so the smooth wall functions run there -- deliberately wrong
        static const bool atmSmooth = std::getenv("BRAE_CONTROL_ATM_WALL_SMOOTH") != nullptr;
        if (atmSmooth && !ctl_.atmWallZ0.empty())
        {
            static bool said = false;
            if (!said)
            {
                std::printf("  *** CONTROL MODE: atmEpsilonWallFunction / atmOmegaWallFunction run as the smooth wall "
                            "functions, z0 left out. This run is deliberately wrong. ***\n");
                said = true;
            }
        }
        fillAtmWallZ0(wall_, fvp_, ctl_.turbWallPatch, atmSmooth ? std::vector<std::vector<scalar>>{} : ctl_.atmWallZ0);
        // ...and the faces of those whose z0 is a table of time, rewritten once a step (applyAtmZ0Time)
        atmWallZ0Slots_ = atmSmooth ? std::vector<AtmZ0Slot>{} : atmWallZ0Slots(fvp_, ctl_.turbWallPatch, ctl_.atmWallZ0Time);
        // each wall's epsilon (omega) blender and lowReCorrection, per face (fillWallBlend): the kernels took
        // omegaWallFunction's binomial and epsilonWallFunction's stepwise on every face, and one lowReCorrection for every
        // wall, on when any epsilon patch set it
        fillWallBlend(wall_, fvp_, ctl_.turbWallPatch, ctl_.turbWallOmega, ctl_.turbWallBlend, ctl_.turbWallLowRe);
        static const bool modelWide = std::getenv("BRAE_CONTROL_EPS_WALL_COEFFS_MODEL") != nullptr;
        if (modelWide)
        {
            static bool told = false;
            if (!told)
            {
                std::printf("  *** CONTROL MODE: epsilonWallFunction takes the model's Cmu, kappa and E on every wall, "
                            "not its patch's. This run is deliberately wrong. ***\n");
                told = true;
            }
            return;
        }
        fillEpsilonWallCoeffs(wall_, fvp_, ctl_.turbWallPatch, ctl_.epsWallCmu, ctl_.epsWallKappa, ctl_.epsWallE,
                              ctl_.omegaWallBeta1);
    }

    // rhoSimpleStep holds nut's patch values from one correctNut to the next, as OpenFOAM does: they move only where correctNut
    // evaluates them, validate() before the first iteration and the end of every turbulence correction, and each momentum
    // assembly's muEff() = mu() + rho*nut reads them with mu's and the registered rho's patch values of the moment. brae made
    // them again at every assembly, and at the first one after U's patch values as read were released: validate()'s
    // fvc::grad(U) reads those, and kOmegaSST's calculated nut, a1 k_b/max(a1 omega_b, b1 F2_b sqrt(S2_b)), takes S2_b from
    // it. MEASURED on validation/rhoTI from 0 (S2 of tests/rho_update_points_vs_openfoam.sh), every solve pinned, against
    // OpenFOAM's instrumented rhoSimpleFoam (tools/dumpPEqn) at iteration 1: muEff on the inlet faces 1.179e-03 in
    // OpenFOAM, a1 k/(a1 omega) of the file's k 0.1 and omega 100, and 4.805e-04 in brae, its b1 F2 sqrt(S2) branch on the
    // flowRateInletVelocity's evaluated U_b; the outlet's and both walls' equal (Arrhenius 6301685). The RAS models' sum
    // only; a laminar, LES or Maxwell step evaluates as before. CONTROL BRAE_CONTROL_RHO_NUT_BOUNDARY_ONE_USE=1: made at
    // every assembly, as before.
    bool DeviceSimpleSolver::holdRhoNutBnd() const
    {
        static const bool oneUse = std::getenv("BRAE_CONTROL_RHO_NUT_BOUNDARY_ONE_USE") != nullptr;
        static const bool lag = std::getenv("BRAE_CONTROL_NUT_BOUNDARY_LAG") != nullptr;
        return compressible_ && ofUpdatePoints_ && ctl_.turbulent && !ctl_.les && !ctl_.maxwell && !ctl_.gnPowerLaw && !oneUse
               && !lag;
    }

    void DeviceSimpleSolver::refreshNutBoundary()
    {
        static const bool lag = std::getenv("BRAE_CONTROL_NUT_BOUNDARY_LAG") != nullptr;
        // `turbulence off`: correct() returns before correctNut (Smagorinsky.C:145, kOmegaSSTBase.C:502, ...), so nut's patch
        // values stay what validate() made, which the first assembly holds (nuEffBndHeld_). Evaluated again here, a wall
        // function that depends on U moved every step: LES/vortexShed's cylinder under Smagorinsky had its Spalding nut
        // 2.8e-13 where OpenFOAM's stays 0, 6.3e-08 on nut's scale (Arrhenius 5905712). CONTROL
        // BRAE_CONTROL_FROZEN_NUT_BOUNDARY_REFRESHED=1: evaluated again, as before.
        static const bool frozenRefreshed = std::getenv("BRAE_CONTROL_FROZEN_NUT_BOUNDARY_REFRESHED") != nullptr;
        if (!ctl_.turbulenceOn && nuEffBndHeldValid_ && !frozenRefreshed)
        {
            return;
        }
        nuEffBndHeldValid_ = false;
        // rhoSimpleStep: nut's patch values as correctNut leaves them (nutBndAll_, what the writer writes and alphat_w
        // reads). They were the last momentum assembly's, one correction behind: OpenFOAM's iteration-1 inlet nut 2883.3 on
        // squareBend was brae's at iteration 2 (Arrhenius 6291525). CONTROL BRAE_CONTROL_NUT_BOUNDARY_LAG=1: as before.
        if (compressible_ && ctl_.turbulent && ofUpdatePoints_ && !lag)
        {
            DeviceBuffer<scalar> muEff;
            deviceHadamard(muEff, th_.rho, dnut_);
            deviceAxpy(1.0, th_.mu, muEff);
            DeviceBuffer<scalar> muEffBnd;
            boundaryNuEff(muEff, muEffBnd);
            if (holdRhoNutBnd())
            {
                deviceCopy(rhoNutBndHeld_, nutBndAll_);
                rhoNutBndHeldValid_ = true;
            }
            return;
        }
        if (!ctl_.turbulent || compressible_ || ctl_.maxwell || lag) return;
        DeviceBuffer<scalar> nuEff;
        deviceCopy(nuEff, dnut_);
        deviceAxpy(1.0, nuConst_, nuEff);
        boundaryNuEff(nuEff, nuEffBndHeld_);
        nuEffBndHeldValid_ = true;
    }
