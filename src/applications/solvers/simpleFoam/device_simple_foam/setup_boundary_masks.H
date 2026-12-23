// set-up: the boundary face centres, adjustPhi's adjustable mask, ddtCorr's boundary mask
// In place in device_simple_foam.cu, inside DeviceSimpleSolver::DeviceSimpleSolver.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
        // flat boundary face centres (patch order, cyclic/cyclicAMI excluded) -- the absolute-position Cf indexing used
        // by the NVRTC coded-BC kernels (aligned to the DeviceBoundary refValue/faceCell order). Built once at setup.
        {
            std::vector<scalar> bx, by, bz;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    const vector& cf = g.Cf()[fvp[pi].start + i];
                    bx.push_back(cf.x); by.push_back(cf.y); bz.push_back(cf.z);
                }
            }
            bndCfX_.copyFrom(bx); bndCfY_.copyFrom(by); bndCfZ_.copyFrom(bz);
        }
        // adjustPhi adjustable mask (patch order = phiBnd_ order): a face is adjustable iff its U patch does NOT
        // fix the flux (zeroGradient/inletOutlet/calculated) -> OF "!fixesValue || isA<inletOutlet>".
        {
            std::vector<label> adj;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                const bool fixed = U.boundary[pi]->fixesValue();
                for (label i = 0; i < fvp[pi].size; ++i)
                    adj.push_back(fixed ? 0 : 1);
            }
            adjustMask_.copyFrom(adj);
        }
        // fvc::ddtCorr's per-boundary-face coefficient mask. OF's ddtScheme::fvcDdtPhiCoeff zeroes the
        // coupling coefficient on exactly two kinds of patch:
        //     if (U.boundaryField()[patchi].fixesValue() || isA<cyclicAMIFvPatch>(...)) ccbf[patchi] = 0
        // The cyclicAMI half is why the missing ddtCorr was never an INTERFACE defect -- OF puts nothing
        // there either. Coupled patches are not in this array at all (phiBnd_ skips them), so they get
        // no correction for free; the mask only has to carry the fixesValue half.
        {
            std::vector<scalar> mask;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                const scalar m01 = U.boundary[pi]->fixesValue() ? scalar(0) : scalar(1);
                for (label i = 0; i < fvp[pi].size; ++i) mask.push_back(m01);
            }
            ddtCorrBndMask_.copyFrom(mask);
        }
