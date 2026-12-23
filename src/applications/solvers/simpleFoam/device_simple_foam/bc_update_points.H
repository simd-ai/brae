// the switch to OpenFOAM's update points, and the inletOutlet faces fresh at construction
// In place in device_simple_foam.cu, at namespace scope.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
    // 1 on an inletOutlet face of f whose dictionary constructor leaves valueFraction 0, on the uncoupled boundary layout
    std::vector<label> DeviceSimpleSolver::ioFreshAtConstruction(
        const GeometricField<scalar>& f,
        const std::vector<FvPatch>& fvp)
    {
        std::vector<label> fresh;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type))
            {
                continue;
            }
            const bool isFresh = f.boundary[pi]->bcCategory() == 3 && !f.boundary[pi]->constructedFullyFixed();
            for (label i = 0; i < fvp[pi].size; ++i)
            {
                fresh.push_back(isFresh ? 1 : 0);
            }
        }
        return fresh;
    }

    void DeviceSimpleSolver::enterOpenFoamUpdatePoints()
    {
        if (ofUpdatePoints_)
        {
            return;
        }
        // kEpsilon's, the kOmegaSST family's and the SpalartAllmaras family's k and epsilon|omega (nuTilda) switch at the
        // turbulence correction on these points (correctTurbulence), so the first step's earlier readers -- the 'calculated'
        // nut patches in the momentum assembly's nuEff, and the stored values the limiter's gradients take -- meet an
        // inletOutlet face before any switch. OpenFOAM's stored patch value is the file's `value` there; brae's construction
        // state is fixedValue(inletValue). MEASURED on RAS/TJunction restarted from brae's own 0.01 (every outlet2 face
        // outflow, the file's k the cells' 0.048 to 0.10 against inletValue 0.2): U 6.3e-04 off the uninterrupted run at
        // 0.02, all of it behind outlet2; with TJunctionFan's inlet 1.4e-04. From rest (value == inletValue) it changes
        // nothing. The seed the other drivers' closures take (DeviceBoundary::ioStored); BRAE_IO_STORED=0 is its control.
        static const bool turbSwitchAtMomentum = std::getenv("BRAE_CONTROL_TURB_SWITCH_AT_MOMENTUM") != nullptr;
        if (!turbSwitchAtMomentum && switchesAtTurbulenceCorrection(ctl_) && ioStoredEnabled())
        {
            // ...but not a face whose constructor fixed it (valueFraction 1, atmBoundaryLayerInletK and Omega): its snGrad() is
            // (refValue - cell)*deltaCoeffs from the start, which a fresh face's 0 replaced in F1's CDkOmega at the first
            // turbulence correction. MEASURED on the bc_rows atmBoundaryLayerInlet rows (k and omega ABL inlets, kOmegaSST):
            // simpleFoam p 1.8e-05, pimpleFoam k 3.1e-04, the pimpleFoam error a pulse leaving the inlet at the first step;
            // the kEpsilon rows, which have no F1, at 1e-11 (Arrhenius 6698956, 6703936).
            // CONTROL BRAE_CONTROL_IO_FRESH_ALL=1: every inletOutlet face fresh, as before.
            static const bool freshAll = std::getenv("BRAE_CONTROL_IO_FRESH_ALL") != nullptr;
            if (freshAll || ioFreshCtor_[0].empty())
            {
                dbK_.ioFresh.copyFrom(dbK_.ioMask.host());
            }
            else
            {
                dbK_.ioFresh.copyFrom(ioFreshCtor_[0]);
            }
            if (freshAll || ioFreshCtor_[1].empty())
            {
                dbEps_.ioFresh.copyFrom(dbEps_.ioMask.host());
            }
            else
            {
                dbEps_.ioFresh.copyFrom(ioFreshCtor_[1]);
            }
        }
        ofUpdatePoints_ = true;
    }
