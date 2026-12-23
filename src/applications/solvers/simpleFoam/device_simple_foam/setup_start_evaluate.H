// set-up: the start's patch values (inletOutlet U as read; the closures' first evaluate)
// In place in device_simple_foam.cu, inside DeviceSimpleSolver::DeviceSimpleSolver.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
        // U's inletOutlet faces as read (InletOutletPatchField keeps the file's value until a flux reaches it): what the first
        // momentum assembly's fvc::grad(U) reads. CONTROL BRAE_CONTROL_IO_GRAD_REDERIVED=1: no stored copy, the faces
        // re-derived from the valueFraction the assembly has just switched, as before.
        if (hasInletOutletU_ && std::getenv("BRAE_CONTROL_IO_GRAD_REDERIVED") == nullptr)
        {
            std::vector<scalar> ub[3];
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                const std::vector<vector>& v = U.boundary[pi]->value();
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    const vector u = static_cast<std::size_t>(i) < v.size() ? v[static_cast<std::size_t>(i)] : vector{0, 0, 0};
                    ub[0].push_back(u.x);
                    ub[1].push_back(u.y);
                    ub[2].push_back(u.z);
                }
            }
            if (static_cast<int>(ub[0].size()) != dbU_.comp[0].n)
            {
                throw std::runtime_error("brae: U's inletOutlet stored values do not span the device boundary");
            }
            for (int k = 0; k < 3; ++k)
            {
                UbIo_[k].copyFrom(ub[k]);
            }
        }
        // kOmegaSST's first correctNut reads fvc::grad(U) with U's patch values as read, what kOmegaSST::validate() finds: nothing has evaluated them yet. deviceBCValue
        // does not give those on an inletOutlet patch before the first deviceUpdateInletOutlet: its faces are still at their inletValue. MEASURED on the 3-D duct from
        // OpenFOAM's iteration 50, outlet inletOutlet with inletValue 0: nut in the outlet column 19x low for iteration 1, reproduced from OpenFOAM's own grad(U) with the
        // outlet at 0 to 6.9e-16, U 3.8e-04 from corrected OpenFOAM after one iteration against 7.2e-15 with the outlet zeroGradient. Released at the first iteration.
        // BRAE_CONTROL_SST_START_EVALUATE=1 takes the old value, the gate's control.
        // Pure LES's validate() is the same correctNut on fvc::grad(U) (eddyViscosity.C:119-122, Smagorinsky.C/WALE.C correctNut),
        // so it reads the same values. It took the inletValue: on LES/vortexShed under Smagorinsky, its outlet `inletOutlet` with
        // value (0.025 0 0) and inletValue (0 0 0), nut 1.0e-05 in the outlet cells where OpenFOAM's is 1.8e-22, and the whole
        // of the gate's 3.0e-06 (1.2e-11 with the outlet zeroGradient, Arrhenius 5905184). BRAE_CONTROL_LES_START_EVALUATE=1
        // takes the old value.
        static const bool sstStartEvaluate = std::getenv("BRAE_CONTROL_SST_START_EVALUATE") != nullptr;
        static const bool lesStartEvaluate = std::getenv("BRAE_CONTROL_LES_START_EVALUATE") != nullptr;
        if (ctl_.turbulent && ((ctl_.sst && !sstStartEvaluate) || (ctl_.les && !lesStartEvaluate)))
        {
            std::vector<scalar> ub[3];
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                const std::vector<vector>& v = U.boundary[pi]->value();
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    const vector u = static_cast<std::size_t>(i) < v.size() ? v[static_cast<std::size_t>(i)] : vector{0, 0, 0};
                    ub[0].push_back(u.x);
                    ub[1].push_back(u.y);
                    ub[2].push_back(u.z);
                }
            }
            if (static_cast<int>(ub[0].size()) != dbU_.comp[0].n)
                throw std::runtime_error("brae: U's patch values as read do not span the device boundary ("
                                         + std::to_string(ub[0].size()) + " faces against "
                                         + std::to_string(dbU_.comp[0].n) + ")");
            for (int k = 0; k < 3; ++k) UbRead_[k].copyFrom(ub[k]);
            // ...and the value whose (v - U_c)*deltaCoeffs is each face's snGrad() as its dictionary constructor leaves the
            // coefficients, for the patch half of validate()'s fvc::grad(U): gaussGrad::correctBoundaryConditions takes the
            // patch's snGrad() (gaussGrad.C:157-167), which a mixed patch forms from valueFraction, refValue and refGrad
            // (mixedFvPatchField.C:255-263, directionMixedFvPatchField.C:139-153), not from the stored value. The constructors
            // of inletOutlet (inletOutletFvPatchField.C:77-79), outletInlet (outletInletFvPatchField.C:77-79) and
            // pressureInletOutletVelocity (pressureInletOutletVelocityFvPatchVectorField.C:95-96) leave valueFraction 0 and
            // refGrad 0, so the snGrad is 0 until the first updateCoeffs whatever value was read: the cell's value here. Every
            // other face keeps its value as read (fixedValue's snGrad is value-based, fvPatchField.C; atmBoundaryLayerInlet's
            // valueFraction 1 with value = refValue under initABL). MEASURED on the bc_rows simpleFoam/uniformTotalPressure
            // restart from iteration 10: OpenFOAM's own restart left its continuous run by p 3.1e-06 at iteration 11 (a local
            // v2412 run), brae's restart equalled brae's continuous one exactly, 2.3e-08 off OpenFOAM's restart at step 20
            // (Arrhenius 6700032). CONTROL BRAE_CONTROL_VALIDATE_SNGRAD_AS_READ=1: the value as read, as before.
            static const bool snAsRead = std::getenv("BRAE_CONTROL_VALIDATE_SNGRAD_AS_READ") != nullptr;
            std::vector<scalar> sn[3] = {ub[0], ub[1], ub[2]};
            label bi = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                const fvPatchField<vector>& pf = *U.boundary[pi];
                const int cat = pf.bcCategory();
                // ...and a held uniformFixedGradient or uniformMixed face, whose coefficients are zero until the first
                // update (fvPatchField::startHeldToEvaluate): fixedGradient's snGrad is gradient_ (fixedGradientFvPatchField.H:204-207)
                const bool zeroCoeffs = (cat == 6) || ((cat == 3 || cat == 4) && !pf.constructedFullyFixed())
                                     || pf.startHeldToEvaluate();
                // ...and a freestreamVelocity face: mixed, its snGrad vf*(refValue - U_c)*deltaCoeffs (refGrad 0) at the
                // constructor's valueFraction, 1 (freestreamVelocityFvPatchVectorField.C:55), so the value whose
                // (v - U_c)*deltaCoeffs that is, vf*refValue + (1 - vf)*U_c: freestreamValue, where the value as read is the
                // last evaluate's blend on a restart. MEASURED on the VFUV restart rows (Arrhenius 6842232): with the value as
                // read, simpleFoam/freestreamVelocity-restart 6.932e-04 off OpenFOAM's restart and rhoSimpleFoam's 2.984e-04,
                // which is OpenFOAM's own restart against its straight run there (a local v2412 run): brae's restart carried
                // what OpenFOAM's loses; with this, 1.883e-11 and 6.668e-13 (6843172; rhoSimpleFoam's with pBoundaryHeld
                // too). BRAE_CONTROL_VALIDATE_SNGRAD_AS_READ=1 takes the value as read here too; CONTROL
                // BRAE_CONTROL_VALIDATE_FREESTREAM_SNGRAD_AS_READ=1 on these faces only
                static const bool fsSnAsRead = std::getenv("BRAE_CONTROL_VALIDATE_FREESTREAM_SNGRAD_AS_READ") != nullptr;
                const std::vector<scalar>* fsVf =
                    (cat == 5 && pf.freestreamValueFraction() && !fsSnAsRead) ? pf.valueFractionPtr() : nullptr;
                const std::vector<vector> fsRef = fsVf ? pf.refValues() : std::vector<vector>();
                for (label i = 0; i < fvp[pi].size; ++i, ++bi)
                {
                    if (zeroCoeffs && !snAsRead)
                    {
                        const vector& uc = U.internal[fvp[pi].faceCells[i]];
                        sn[0][bi] = uc.x;
                        sn[1][bi] = uc.y;
                        sn[2][bi] = uc.z;
                    }
                    else if (fsVf && !snAsRead)
                    {
                        const vector& uc = U.internal[fvp[pi].faceCells[i]];
                        const scalar f = (*fsVf)[static_cast<std::size_t>(i)];
                        const vector& r = fsRef[static_cast<std::size_t>(i)];
                        sn[0][bi] = f * r.x + (scalar(1) - f) * uc.x;
                        sn[1][bi] = f * r.y + (scalar(1) - f) * uc.y;
                        sn[2][bi] = f * r.z + (scalar(1) - f) * uc.z;
                    }
                }
            }
            for (int k = 0; k < 3; ++k)
            {
                UbReadSn_[k].copyFrom(sn[k]);
            }
        }
