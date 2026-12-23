// HbyA's patch values: U's evaluate before it, constrainHbyA
// In place in device_simple_foam.cu, inside DeviceSimpleSolver::correctPressureVelocity.
// It declares hxb, hyb and hzb, which the function reads after it.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
        // OF's U.correctBoundaryConditions() -- which solve() runs at the end of the momentum predictor
        // and pEqn.H runs again after the velocity correction. It matters for a WEDGE because its value
        // is the ROTATED cell velocity: brae holds that as a mixed refValue computed from U, so a
        // refValue left over from before the predictor is a value for the wrong U. The error is
        // d*(U_old - U_new) with d = 0.5*(1 - cos 2th) ~ 1.9e-3, which on movingCone's first step (U
        // starting from zero) put a spurious 4e-11 through every one of the 1900 wedge faces -- summing
        // to a leak the pressure equation answered with an equal, entirely fictitious inflow at `left`.
        if (hasWedge_) deviceUpdateWedge(dbU_, Uk_[0], Uk_[1], Uk_[2]);
        // ...and a SYMMETRY patch for the same reason: its mixed refValue is the slip projection of
        // the cell velocity at the time it was built, and it was built at the top of the momentum
        // predictor. On a plane whose normal is not an axis the blend with the solved U_c is a value
        // for the wrong velocity: n.U_b = sum_k n_k(1-|n_k|) dU_k instead of OpenFOAM's exact zero.
        // Nothing in the pressure stage reads it (HbyA_b is projected afresh below), but the closures
        // do, after the corrector -- item 13; tests/legacy_symmetry_refresh.sh.
        if (hasSym_) deviceUpdateSymmetry(dbU_, Uk_[0], Uk_[1], Uk_[2]);
        // ...and pressureInletOutletVelocity, on pimpleStep and step(): that evaluate re-runs the patch's updateCoeffs
        // (pressureInletOutletVelocityFvPatchVectorField.C:170-183) on the flux as it stands and the SOLVED cells, so an
        // inflow face holds n(n.U_c) of the new U. brae's mixed refValue still held n(n.U_c) of the cells before the
        // solve. On an axis-aligned inlet the normal component is zeroGradient and the value comes out right anyway; on a
        // tilted one every component blends the old cells with the new, and the total pressure assembled next reads it.
        // Only where that solve ran, i.e. before the FIRST pressure corrector: OpenFOAM's later correctors start from the
        // U.correctBoundaryConditions() of the corrector before them (pEqn.H), which pimpleStep already runs after each
        // corrector. Re-evaluating at every corrector gives the same values there but hid that later call from its gate:
        // BRAE_CONTROL_PIOV_ASSEMBLY_ONLY read 1.1e-10 instead of 6.7e-05 (Arrhenius 5796581).
        //   BRAE_CONTROL_PIOV_NO_SOLVE_EVAL=1  a gate's control, deliberately wrong: not re-evaluated here
        static const bool piovNoSolveEval = std::getenv("BRAE_CONTROL_PIOV_NO_SOLVE_EVAL") != nullptr;
        if (hasPiov_ && ofUpdatePoints_ && !piovNoSolveEval && ctl_.innerCorrector == 0 && ctl_.momentumPredictor)
        {
            deviceUpdatePressureInletOutletVelocity(dbU_, phiBnd_, Uk_[0], Uk_[1], Uk_[2], /*directionMixed=*/true);
        }
        DeviceBuffer<scalar> hxb,hyb,hzb;
        deviceBCValue(dbU_.comp[0],HbyA[0],hxb);
        deviceBCValue(dbU_.comp[1],HbyA[1],hyb);
        deviceBCValue(dbU_.comp[2],HbyA[2],hzb);
        // ...and on a wedge the value is HbyA's OWN rotated cell value: the blend above went through a
        // refValue built from U, which is a different field. OF's H() inherits psi's BC types and rotates
        // itself, so this is what pEqn.H's fvc::flux(HbyA) sees on the wedge planes -- and it makes that
        // flux identically zero, as the constraint requires.
        if (hasWedge_) deviceWedgeFaceValue(dbU_, HbyA[0], HbyA[1], HbyA[2], hxb, hyb, hzb);
        // constrainHbyA at mixed velocity faces (OF resets phiHbyA_b = U_b.Sf at fixesValue patches): use U_b not HbyA_b.
        if (hasMixed_) deviceConstrainMixedHbyA(dbU_, Uk_[0], Uk_[1], Uk_[2], hxb, hyb, hzb);
        // ...and those are U's STORED patch values (constrainHbyA.C:58-69, HbyAbf[patchi] = U.boundaryField()[patchi]), what
        // the last evaluate left, not the cells re-blended with the valueFraction the momentum assembly has just rebuilt.
        // The two agree once a momentum solve has evaluated U; with momentumPredictor off nothing has at the first corrector,
        // so OpenFOAM's HbyA_b is the previous step's evaluate (at step 1 the file's value) while the re-blend used the new
        // valueFraction: airFoil2D under pimpleFoam, 6.9e-05 (p) at step 1 and 2.7e-04 at step 2; 2.2e-06 with the stored
        // values, as with the predictor (Arrhenius 5855633). CONTROL BRAE_CONTROL_FREESTREAM_HBYA_REBLEND=1: the re-blend
        static const bool hbyaReblend = std::getenv("BRAE_CONTROL_FREESTREAM_HBYA_REBLEND") != nullptr;
        if (hasMixed_ && freestreamStored() && !hbyaReblend)
        {
            const DeviceBuffer<scalar>* stored[3] = {&UbStored_[0], &UbStored_[1], &UbStored_[2]};
            DeviceBuffer<scalar> hb3[3];
            deviceCopy(hb3[0], hxb);
            deviceCopy(hb3[1], hyb);
            deviceCopy(hb3[2], hzb);
            deviceStoredFreestreamValues(dbU_, stored, hb3);
            deviceCopy(hxb, hb3[0]);
            deviceCopy(hyb, hb3[1]);
            deviceCopy(hzb, hb3[2]);
        }
        // ...and the reverse at inletOutlet, which OF marks assignable and therefore does NOT constrain:
        // HbyA_b there is the zero-gradient value it was born with, NOT the clamped inlet velocity. The
        // evaluation above went through U's descriptor, which on a BACKFLOW face returns inletValue (0),
        // so phiHbyA_b would be zero on exactly the faces where OF lets the flux through. Measured on
        // pimpleFoam/RAS/TJunction, whose outlet1 reverses at step 2: p in the boundary-adjacent cell was
        // 0.54 low and the backflow velocity 3x OF's (U L2 1.0e-01).
        if (hasInletOutletU_)
        {
            DeviceBuffer<scalar> ex, ey, ez;
            deviceBCValue(dbExtrap_, HbyA[0], ex);
            deviceBCValue(dbExtrap_, HbyA[1], ey);
            deviceBCValue(dbExtrap_, HbyA[2], ez);
            deviceExtrapolateIOHbyA(dbU_, ex, ey, ez, hxb, hyb, hzb);
        }
        // ...and at pressureInletOutletVelocity, assignable as well (pressureInletOutletVelocityFvPatchVectorField.H:162):
        // HbyA_b is rAU*UEqn.H()'s own, extrapolatedCalculated (fvMatrix.C H() and A()), i.e. the CELL value. Through U's
        // per-component descriptor it was d_k*ref_k + (1 - d_k)*HbyA_c: on an axis-aligned face that differs only in the
        // tangential components, which carry no flux; on a tilted face phiHbyA_b differs. pimpleStep and step() only.
        //   BRAE_CONTROL_PIOV_HBYA_DESCRIPTOR=1  a gate's control, deliberately wrong: HbyA_b through U's descriptor
        static const bool piovHbyADescriptor = std::getenv("BRAE_CONTROL_PIOV_HBYA_DESCRIPTOR") != nullptr;
        if (hasPiov_ && ofUpdatePoints_ && !piovHbyADescriptor)
        {
            DeviceBuffer<scalar> cx;
            DeviceBuffer<scalar> cy;
            DeviceBuffer<scalar> cz;
            deviceGatherPatchInternal(dbU_.comp[0], HbyA[0], cx);
            deviceGatherPatchInternal(dbU_.comp[0], HbyA[1], cy);
            deviceGatherPatchInternal(dbU_.comp[0], HbyA[2], cz);
            deviceSelectPiovHbyA(dbU_, cx, cy, cz, hxb, hyb, hzb);
        }
        // slip/symmetry: OF constrainHbyA sets HbyA_b = U_b (= U.boundaryField, the slipped velocity) at every
        // non-assignable patch, NOT the projected HbyA. Project the cell U (HbyA_b = U_c - n(n.U_c) = U_b), matching
        // OF byte-for-byte and the mixed path above (both use U_b). Wall flux is still exactly 0 (normal removed).
        if (hasSym_) deviceConstrainSymmetryHbyA(dbU_, Uk_[0], Uk_[1], Uk_[2], hxb, hyb, hzb);
        // ...and at fixedGradient, assignable too (fvPatchField.H:193, which fixedGradientFvPatchField.H does not
        // override, so constrainHbyA.C:56-69 leaves it): HbyA_b is rAU*UEqn.H()'s own extrapolated cell value
        // (fvMatrix.C:1321, :1335-1340), not the cell plus gradient/deltaCoeffs U's descriptor gave above, which put
        // g/deltaCoeffs*Sf more on every face of phiHbyA. MEASURED on the bc_rows channel's outlet (U fixedGradient
        // (2 0 0), 0.05 m cells, p fixedValue 0): p 0.205 (simpleFoam) and 0.397 (pimpleFoam) from OpenFOAM at step 20, a
        // near-uniform 0.25 offset set at the outlet column (Arrhenius 6698956); on rhoSimpleFoam's (gradient (4 0 0))
        // iteration 1 was U 1.2e-04 and the outlet flux 8.7e-05 from OpenFOAM (Arrhenius 6704680). Every driver on this
        // solver takes it, rhoSimpleFoam included.
        // CONTROL BRAE_CONTROL_FIXED_GRADIENT_HBYA_DESCRIPTOR=1: through U's descriptor, as before.
        static const bool fgHbyADescriptor = std::getenv("BRAE_CONTROL_FIXED_GRADIENT_HBYA_DESCRIPTOR") != nullptr;
        if (hasFixedGradientU_ && !fgHbyADescriptor)
        {
            DeviceBuffer<scalar>* hb[3] = {&hxb, &hyb, &hzb};
            for (int k = 0; k < 3; ++k)
            {
                DeviceBuffer<scalar> c;
                deviceGatherPatchInternal(dbU_.comp[k], HbyA[k], c);
                const int n = static_cast<int>(hb[k]->size());
                takeMaskedK<<<nBlocks(n), TPB>>>(
                    n,
                    fgHbyAMaskU_.data(),
                    c.data(),
                    hb[k]->data());
                cudaCheck(cudaGetLastError(), "fixedGradient HbyA");
            }
        }
        // ...and at directionMixed, which is not assignable (directionMixedFvPatchField.H:133), so constrainHbyA.C:56-69 takes
        // U_b on every component: on a component the descriptor gave HbyA_c + refGrad/deltaCoeffs for, U_c + refGrad/deltaCoeffs.
        // U_b is what the last evaluate left, which on this solver's points is the cells' blend as they stand. MEASURED on the
        // bc rows' outlet arm (y held, x free) through the descriptor: p 9.8e-03 (simpleFoam), 8.3e-03 (pimpleFoam), U 8.4e-05
        // (rhoSimpleFoam) from OpenFOAM at step 20; the inlet arm, whose free components carry no flux, cannot see it
        // (Arrhenius 6740599). CONTROL BRAE_CONTROL_DIRECTION_MIXED_HBYA_DESCRIPTOR=1: through U's descriptor
        static const bool dmixHbyADescriptor = std::getenv("BRAE_CONTROL_DIRECTION_MIXED_HBYA_DESCRIPTOR") != nullptr;
        if (hasDirectionMixedU_ && !dmixHbyADescriptor)
        {
            DeviceBuffer<scalar>* hb[3] = {&hxb, &hyb, &hzb};
            for (int k = 0; k < 3; ++k)
            {
                DeviceBuffer<scalar> ub;
                deviceBCValue(dbU_.comp[k], Uk_[k], ub);
                const int n = static_cast<int>(hb[k]->size());
                takeMaskedK<<<nBlocks(n), TPB>>>(
                    n,
                    dmixFaceU_.data(),
                    ub.data(),
                    hb[k]->data());
                cudaCheck(cudaGetLastError(), "directionMixed HbyA");
            }
        }
        // ...and at permeableAlphaPressureInletOutletVelocity, assignable as well (its .H:185 overrides mixed's false, so
        // constrainHbyA.C:56-69 leaves it): HbyA_b is rAU*UEqn.H()'s extrapolated cell value, not the U_b the mixed rule
        // above took. MEASURED on the bc_rows permeable rows at step 20, under this control: simpleFoam 3.6, pimpleFoam
        // 1.5e-02, rhoSimpleFoam 0.72 from OpenFOAM (Arrhenius 6710996; see updatePermeableU for the rows without it).
        // CONTROL BRAE_CONTROL_PERMEABLE_U_HBYA_U=1: U_b, as before.
        static const bool permHbyAU = std::getenv("BRAE_CONTROL_PERMEABLE_U_HBYA_U") != nullptr;
        if (hasPermeableU_ && !permHbyAU)
        {
            DeviceBuffer<scalar>* hb[3] = {&hxb, &hyb, &hzb};
            for (int k = 0; k < 3; ++k)
            {
                DeviceBuffer<scalar> c;
                deviceGatherPatchInternal(dbU_.comp[k], HbyA[k], c);
                const int n = static_cast<int>(hb[k]->size());
                takeMaskedK<<<nBlocks(n), TPB>>>(
                    n,
                    permMaskU_.data(),
                    c.data(),
                    hb[k]->data());
                cudaCheck(cudaGetLastError(), "permeable HbyA");
            }
        }
        // ...and at the pressure-driven velocity inlets, every kind assignable (pressureInletVelocityFvPatchVectorField.H:155
        // and the others'), so constrainHbyA.C:56-69 leaves rAU*UEqn.H()'s extrapolated cell value there too.
        // CONTROL BRAE_CONTROL_PRESSURE_FLUX_U_HBYA_U=1: U_b, as the mixed rule above leaves it.
        static const bool pfHbyAU = std::getenv("BRAE_CONTROL_PRESSURE_FLUX_U_HBYA_U") != nullptr;
        if (hasPressureFluxU_ && !pfHbyAU)
        {
            DeviceBuffer<scalar>* hb[3] = {&hxb, &hyb, &hzb};
            for (int k = 0; k < 3; ++k)
            {
                DeviceBuffer<scalar> c;
                deviceGatherPatchInternal(dbU_.comp[k], HbyA[k], c);
                const int n = static_cast<int>(hb[k]->size());
                takeMaskedK<<<nBlocks(n), TPB>>>(
                    n,
                    pfMaskU_.data(),
                    c.data(),
                    hb[k]->data());
                cudaCheck(cudaGetLastError(), "pressure-flux HbyA");
            }
        }
        // ...and at fluxCorrectedVelocity, a zeroGradient and assignable (fvPatchField.H's default), so constrainHbyA.C:56-69
        // leaves rAU*UEqn.H()'s extrapolated cell value there; the descriptor would hand U's stored value (ioFresh).
        if (hasFluxCorrectedU_)
        {
            DeviceBuffer<scalar>* hb[3] = {&hxb, &hyb, &hzb};
            for (int k = 0; k < 3; ++k)
            {
                DeviceBuffer<scalar> c;
                deviceGatherPatchInternal(dbU_.comp[k], HbyA[k], c);
                const int n = static_cast<int>(hb[k]->size());
                takeMaskedK<<<nBlocks(n), TPB>>>(
                    n,
                    fcMaskU_.data(),
                    c.data(),
                    hb[k]->data());
                cudaCheck(cudaGetLastError(), "fluxCorrectedVelocity HbyA");
            }
        }
        // ...and at fixedFluxExtrapolatedPressure on p where U fixes its value: constrainHbyA asks for that type and leaves
        // rAU*UEqn.H()'s extrapolated cell value (constrainHbyA.C:56-67), so constrainPressure's gradient carries the cells'
        // HbyA flux through the face where fixedFluxPressure's carries U_b's. MEASURED by the bc_rows premise (OpenFOAM
        // against itself with fixedFluxPressure on the channel's walls): p 9.4e-03 simpleFoam, 1.1e-02 pimpleFoam, U 4.3e-04
        // rhoSimpleFoam apart at step 20 (local, 2026-12-15). CONTROL BRAE_CONTROL_FFEP_HBYA_U=1 (constrainHbyATakesU)
        if (hasFfepP_)
        {
            DeviceBuffer<scalar>* hb[3] = {&hxb, &hyb, &hzb};
            for (int k = 0; k < 3; ++k)
            {
                DeviceBuffer<scalar> c;
                deviceGatherPatchInternal(dbU_.comp[k], HbyA[k], c);
                const int n = static_cast<int>(hb[k]->size());
                takeMaskedK<<<nBlocks(n), TPB>>>(
                    n,
                    ffepMaskP_.data(),
                    c.data(),
                    hb[k]->data());
                cudaCheck(cudaGetLastError(), "fixedFluxExtrapolatedPressure HbyA");
            }
        }
