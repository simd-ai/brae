// set-up: fixedFluxPressure's faces and pcorr's boundary
// In place in device_simple_foam.cu, inside DeviceSimpleSolver::DeviceSimpleSolver.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
        // fixedFluxPressure: the pressure corrector runs constrainPressure on every assembly (constrainPressure.C:60-77),
        // rho-weighted under rhoSimpleFoam (constrainPressureGradients).
        // nSnGradFaces counts exactly the updateable-snGrad faces, so a plain fixedGradient (legitimately
        // construction-frozen) is not one.
        // pcorr's boundary, for CorrectPhi. OF builds it as zeroGradient EVERYWHERE except the patches
        // where p itself fixes a value, which become fixedValue 0 (CorrectPhi.C:56-70). It is p's
        // geometry with p's types thrown away, so it is built here beside dbP_ rather than derived at
        // the call site -- the two must see the same patch order or the flux correction lands on the
        // wrong faces.
        {
            GeometricField<scalar> pc;
            pc.internal.assign(static_cast<std::size_t>(m.nCells()), scalar(0));
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (p.boundary[pi]->fixesValue())
                    pc.boundary.push_back(std::make_unique<FixedValuePatchField<scalar>>(
                        fvp[pi], true, scalar(0), std::vector<scalar>{}));
                else
                    pc.boundary.push_back(std::make_unique<ZeroGradientPatchField<scalar>>(fvp[pi]));
            }
            pc.evaluateBoundary();
            dbPcorr_ = buildDeviceBoundary(pc, fvp, g);
        }
