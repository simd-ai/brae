// set-up: the wall mask, the wall distance on the patches, kLowReWallFunction
// In place in device_simple_foam.cu, inside DeviceSimpleSolver::DeviceSimpleSolver.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
        // per-boundary-face wall mask + nearWallDist y (for the true boundary nut = nutkWallFunction at walls).
        {
            const std::vector<std::vector<scalar>> yW = nearWallDist(m, g, fvp);
            std::vector<label> isW;
            std::vector<scalar> yv;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                const bool wall = nutWallPatch(pi);   // the faces the nut wall function writes
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    isW.push_back(wall ? 1 : 0);
                    yv.push_back(wall ? yW[pi][i] : 0.0);
                }
            }
            bndIsWall_.copyFrom(isW);
            bndY_.copyFrom(yv);
        }
        // kLowReWallFunction on k: which faces, with what coefficients (the patch's wall coefficients and its own entries,
        // kLowReWallFunctionFvPatchScalarField.C:91-102, :164-166), and their wall distance (setKLowReWallY)
        if (k && ctl.turbulent && !ctl.sa && !ctl.les)
        {
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                const KLowReSpec* spec = k->boundary[pi]->kLowReWall();
                if (!spec || fvp[pi].size == 0)
                {
                    continue;
                }
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    throw std::runtime_error("brae: kLowReWallFunction on the coupled patch " + fvp[pi].name + ".");
                }
                // kOmegaSSTLM updates k's patches before F1, not at kEqn (correctTurbulence's kUpdateAtKEqn), which the
                // low-Re value would then miss by one omega solve
                if (ctl.lm)
                {
                    throw std::runtime_error("brae: kLowReWallFunction on patch " + fvp[pi].name + " under kOmegaSSTLM, "
                                             "whose closure here updates k's patches before F1 rather than at kEqn "
                                             "(kOmegaSSTBase.C:600). Refusing rather than set the wall k one omega solve "
                                             "early.");
                }
                const WallFunctionCoeffs& wc = k->boundary[pi]->wallCoeffs();
                KLowReWallCase co;
                co.Cmu25 = std::sqrt(std::sqrt(wc.Cmu));
                co.kappa = wc.kappa;
                co.yPlusLam = wc.yPlusLam();
                co.Ceps2 = spec->Ceps2;
                co.Ck = spec->Ck;
                co.Bk = spec->Bk;
                co.C = spec->C;
                kLowRePatches_.emplace_back(pi, co);
            }
            if (!kLowRePatches_.empty())
            {
                std::vector<label> face;
                std::vector<KLowReWallCase> co;
                for (const auto& e : kLowRePatches_)
                {
                    for (label i = 0; i < fvp[e.first].size; ++i)
                    {
                        face.push_back(patchStart_[e.first] + i);
                        co.push_back(e.second);
                    }
                }
                kLowReFace_.copyFrom(face);
                kLowReCo_.copyFrom(co);
                setKLowReWallY(m, g, fvp);
                std::printf("  kLowReWallFunction on %zu patch(es): k's wall value set at every kEqn\n",
                            kLowRePatches_.size());
            }
        }
