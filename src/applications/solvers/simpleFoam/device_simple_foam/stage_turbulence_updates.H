// the turbulence correction's patch updates (k and epsilon|omega|nuTilda), in the closures' order
// In place in device_simple_foam.cu, inside DeviceSimpleSolver::correctTurbulence.
// It declares storedGrad, kStored, epsStored and kUpdateAtKEqn, which the function reads after it.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
        // a mapped k|nuTilda or epsilon|omega patch takes its mapped values at its own equation's first assembly
        applyMappedStart(2);
        applyMappedStart(3);
        // TURBULENT INLETS, refreshed HERE and not in the momentum predictor.
        //
        // OF's rule is structural, not per-case: a boundary condition updates when ITS OWN equation is
        // assembled. `turbulentIntensityKineticEnergyInlet` and `turbulentMixingLengthDissipationRateInlet`
        // are k/epsilon BCs, so their updateCoeffs() fires inside kEqn/epsEqn -- which live in
        // kEpsilon::correct() (kEpsilon.C:252,273), called LAST in the outer iteration
        // (rhoSimpleFoam.C:86, after UEqn/EEqn/pEqn). Momentum therefore always sees the PREVIOUS
        // iteration's k, epsilon and nut boundary values.
        //
        // brae refreshed them at the top of solveMomentumPredictor, one phase early. Measured cost on
        // squareBend at iteration 1: the inlet `calculated` nut is built as Cmu*k_b^2/eps_b, so an inlet
        // k already recomputed from THIS iteration's U (1026, = 1.5*(0.05*523.087)^2) made the inlet
        // boundary diffusivity 3.36e-02 against OF's 2.14e-04 -- 157x. That fed the inlet's momentum
        // internalCoeffs (157x), hence Upred (4.76e-02), hence HbyA, phiHbyA, phid, p and U. The 22400
        // WALL faces and the outlet matched OF exactly throughout; only the 400 inlet faces were wrong.
        //
        // A3 fixed these inlets being FROZEN at set-up. This is that fix landing one phase too early.
        //
        // pimpleStep reads what OpenFOAM's updateCoeffs read, in OpenFOAM's order. kEpsilon::correct updates
        // epsilon's boundary first (kEpsilon.C:247), so the mixing-length inlet takes k's patch value as k's
        // LAST evaluate left it, the previous step's (on the first step, the value read from 0/k); k's own
        // boundary moves later, in kEqn's constructor (:273), from U's patch value after the last pressure
        // corrector. kOmegaSSTBase::correct has the same order (kOmegaSSTBase.C:541, 600). The refValue
        // arrays are those values only on a fixedValue face: on RAS/TJunction's pressureInletOutletVelocity
        // inlet U's refValue is the tangential velocity, 0, so the inlet k was EXACTLY 0 from step 2 (and
        // epsilon with it), where OpenFOAM's is 1.5 (I |U_b|)^2 = 4.03e-6 at step 2 on the middle face.
        // rhoSimpleStep takes them here too (enterOpenFoamUpdatePoints). CONTROL BRAE_CONTROL_TURB_INLET_REFVALUE=1: the
        // refValue form on every step, as before.
        //
        // THE FLUX SWITCHES of the two fields (inletOutlet, and the inlets above, which derive from it) move
        // here on pimpleStep and step() as well: valueFraction = neg(phi) is set in the same updateCoeffs, from the flux
        // the LAST pressure corrector made. At the momentum assembly they read the flux from before the
        // step, which on RAS/TJunction is zero at step 1: there the inlet and outlet1 stayed zeroGradient
        // through step 1, where OpenFOAM's had switched to inflow (outlet1's k and epsilon written at their
        // inletValues 0.2 and 200 by OpenFOAM, at the cells' values by brae). kEpsilon and the kOmegaSST family
        // (switchesAtTurbulenceCorrection): the switched boundary is also what the closures' gradients would then
        // read, and these two are handed the stored values below. kOmegaSSTBase::correct switches omega first, in
        // omega_.boundaryFieldRef().updateCoeffs() at the top (kOmegaSSTBase.C:541), and k in kEqn's constructor
        // after omega is solved (:600), from the same flux; see tests/pimple_tjunction_sst_vs_openfoam.sh for the
        // measurement. CONTROL BRAE_CONTROL_TURB_SWITCH_AT_MOMENTUM=1: the momentum assembly's switch, as before.
        static const bool inletRefValue = std::getenv("BRAE_CONTROL_TURB_INLET_REFVALUE") != nullptr;
        static const bool switchAtMomentum = std::getenv("BRAE_CONTROL_TURB_SWITCH_AT_MOMENTUM") != nullptr;
        const bool switchHere = ofUpdatePoints_ && !switchAtMomentum && switchesAtTurbulenceCorrection(ctl_);
        const bool patchValues = hasTurbInlet_ && ofUpdatePoints_ && !inletRefValue;
        DeviceBuffer<scalar> kb;
        if (patchValues) deviceBCValue(dbK_, dk_, kb);   // before either field's boundary moves
        // ...and the STORED patch values of both fields, for the gradients the two equations take. OpenFOAM's
        // updateCoeffs above moves refValue and valueFraction, never the stored value, so the limitedLinear
        // limiter's fvc::grad(k) and fvc::grad(epsilon) (LimitedScheme.C:56) still read what the last evaluate
        // left: 0.2 on the TJunction inlet at step 1, the file's value, where the switched boundary now gives
        // 1.5 (I |U_b|)^2 = 1.0e-6. Taken after the switches, k was 1.28e-5 off OpenFOAM in the three cell
        // columns behind the inlet at step 1 (tight solves, every boundary value equal). The kOmegaSST family reads
        // them in more places: CDkOmega's fvc::grad(k) and fvc::grad(omega) and F1's patch half (kOmegaSSTBase.C:557-562)
        // as well as the two equations' limiters and non-orthogonal corrections. omegaWallFunction's own faces are the
        // exception: its updateCoeffs sets them (omegaWallFunctionFvPatchScalarField.C:167-177), and the closure keeps
        // that. RNGkEpsilon and realizableKE share kEpsilon's closure, unmeasured with this. CONTROL
        // BRAE_CONTROL_TURB_GRAD_AFTER_UPDATE=1: the closure's own values, as before.
        static const bool gradAfterUpdate = std::getenv("BRAE_CONTROL_TURB_GRAD_AFTER_UPDATE") != nullptr;
        const bool storedGrad = switchHere && !gradAfterUpdate;
        DeviceBuffer<scalar> kStored;
        DeviceBuffer<scalar> epsStored;
        if (storedGrad)
        {
            deviceBCValue(dbK_, dk_, kStored);   // SpalartAllmaras: the k slot holds nuTilda, and there is no second field
            if (!ctl_.sa)
            {
                deviceBCValue(dbEps_, de_, epsStored);
            }
        }
        if (switchHere) deviceUpdateInletOutlet(dbEps_, phiBnd_);
        if (patchValues)
            deviceUpdateTurbulentInletSecond(kb, mlMask_, mlLength_,
                                             mixingLengthInletCmu(ctl_), dbEps_,
                                             (mixingLengthInletPatchCmu(ctl_) && mlCmu_.size()) ? &mlCmu_ : nullptr);
        // ...and epsilon's or omega's coded and expression conditions, in the same updateCoeffs (codedTurbulenceAtClosure)
        if (codedTurbulenceAtClosure() && !ctl_.sa)
        {
            updateCodedAndExprTurbulence(3);
            if (storedGrad)
            {
                storeCodedAndExprFixedFaces(3, epsStored);
            }
        }
        // k's own updateCoeffs: its flux switch and its turbulentIntensityKineticEnergyInlet, from U's patch values (which the
        // turbulence correction does not move). The kOmegaSST family runs them where kEqn is constructed, after omega is solved
        // (kOmegaSSTBase.C:600), handing them to the closure: CDkOmega and F1 are taken before that (:556-560), and F1's patch
        // half reads k's snGrad under the coefficients the LAST updateCoeffs left -- on the first iteration the constructor's,
        // valueFraction 0, so snGrad 0 on an intensity inlet. Switched first, it read (refValue - k_c)*deltaCoeffs there. MEASURED
        // (incompressible/simpleFoam/squareBend under kOmegaSST from rest, tight solves, iteration 1): F1 on the inlet faces
        // 0.033 where OpenFOAM's is 0.996, k 2.1e-04 from OpenFOAM through the two equations' boundary diffusivities; see
        // tests/simple_sst_inlet_order_vs_openfoam.sh. The other closures read nothing of k's boundary before their k (or
        // nuTilda) equation and keep the switch here. CONTROL BRAE_CONTROL_SST_K_UPDATE_BEFORE_F1=1: the switch here, as before.
        static const bool kUpdateBeforeF1 = std::getenv("BRAE_CONTROL_SST_K_UPDATE_BEFORE_F1") != nullptr;
        const std::function<void()> kUpdate = [&]()
        {
            updateCopiedK();
            // kLowReWallFunction's updateCoeffs, from k's cells as they stand at kEqn
            updateKLowReWall(storedGrad ? &kStored : nullptr);
            if (switchHere)
            {
                deviceUpdateInletOutlet(dbK_, phiBnd_);
            }
            if (patchValues)
            {
                DeviceBuffer<scalar> ub[3];
                for (int k = 0; k < 3; ++k)
                {
                    deviceBCValue(dbU_.comp[k], Uk_[k], ub[k]);
                }
                deviceUpdateTurbulentInletK(ub[0], ub[1], ub[2], tiMask_, tiIntensity_, dbK_);
            }
            // ...and k's (or nuTilda's) coded and expression conditions (codedTurbulenceAtClosure)
            if (codedTurbulenceAtClosure())
            {
                updateCodedAndExprTurbulence(2);
                if (storedGrad)
                {
                    storeCodedAndExprFixedFaces(2, kStored);
                }
            }
        };
        // (not under BRAE_CONTROL_TURB_INLET_REFVALUE, whose refValue form below updates k's inlet and reads it at once)
        const bool kUpdateAtKEqn = ctl_.turbulent && !ctl_.les && ctl_.sst && !ctl_.lm && !kUpdateBeforeF1
                                   && (patchValues || !hasTurbInlet_);
        if (!kUpdateAtKEqn)
        {
            kUpdate();
        }
        if (!patchValues && hasTurbInlet_)
        {
            deviceUpdateTurbulentInletK(dbU_, tiMask_, tiIntensity_, dbK_);
            deviceUpdateTurbulentInletSecond(dbK_, mlMask_, mlLength_,
                                             mixingLengthInletCmu(ctl_), dbEps_,
                                             (mixingLengthInletPatchCmu(ctl_) && mlCmu_.size()) ? &mlCmu_ : nullptr);
        }
        // The no-penetration oracle on the boundary velocity THIS function hands the closures.
        // OpenFOAM's basicSymmetry evaluate() gives U_b = U_c - n(n.U_c), so n.U_b == 0 at every call.
        // brae holds a symmetry patch as a mixed refValue rebuilt from U_c (symUpdateKernel), and a
        // refValue built before the momentum solve, blended with the corrected U_c, is a value for the
        // wrong velocity on any plane whose normal is not an axis -- an axis-aligned plane's normal
        // refValue is identically zero and cannot go stale. Printed, not asserted:
        // tests/legacy_symmetry_refresh.sh reads it. Before the refreshes below the momentum solve
        // and the corrector existed it printed 1.01e-01 against |U_b| = 0.266 at iteration 1 of
        // validation/slipTurb from rest (38% penetration), 2.3e-02 at iteration 8; with them, 1e-16.
        if (hasSym_ && symCheckOn())
        {
            DeviceBuffer<scalar> ub[3];
            for (int k = 0; k < 3; ++k) deviceBCValue(dbU_.comp[k], Uk_[k], ub[k]);
            const std::vector<scalar> bx = ub[0].host(), by = ub[1].host(), bz = ub[2].host();
            const std::vector<scalar> nx = dbU_.nx.host(), ny = dbU_.ny.host(), nz = dbU_.nz.host();
            const std::vector<label> sym = dbU_.comp[0].symMask.host();
            scalar maxPen = 0.0, maxU = 0.0;
            int nSym = 0;
            for (int i = 0; i < dbU_.n; ++i)
            {
                if (!sym[i]) continue;
                ++nSym;
                maxPen = std::fmax(maxPen, std::fabs(nx[i] * bx[i] + ny[i] * by[i] + nz[i] * bz[i]));
                maxU   = std::fmax(maxU, std::sqrt(bx[i] * bx[i] + by[i] * by[i] + bz[i] * bz[i]));
            }
            std::printf("symmetry closure check: max|n.U_b| = %.6e  max|U_b| = %.6e  (%d symmetry faces)\n",
                        maxPen, maxU, nSym);
        }
