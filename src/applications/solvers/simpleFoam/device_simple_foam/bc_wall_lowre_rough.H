// kLowReWallFunction and nutkRoughWallFunction
// In place in device_simple_foam.cu, at namespace scope.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
    // kLowReWallFunction's y, turbulenceModel::y()[patchi] (nearWallDist, kLowReWallFunctionFvPatchScalarField.C:156), per
    // face of kLowReFace_
    void DeviceSimpleSolver::setKLowReWallY(
        const PrimitiveMesh& m,
        const FvGeometry& g,
        const std::vector<FvPatch>& fvp)
    {
        const std::vector<std::vector<scalar>> yW = nearWallDist(m, g, fvp);
        std::vector<scalar> y;
        for (const auto& e : kLowRePatches_)
        {
            for (label i = 0; i < fvp[e.first].size; ++i)
            {
                y.push_back(yW[e.first][i]);
            }
        }
        kLowReY_.copyFrom(y);
    }

    // kLowReWallFunction::updateCoeffs on every face that carries it, from k's cells as they stand (the caller runs this where
    // kEqn's fvMatrix is constructed, fvMatrix.C:396), and into `stored` too when the closure's gradients read stored patch
    // values. nu_w is turbulenceModel::nu(patchi): mu_b/rho_b when compressible (nuWallBnd_), the constant nu otherwise.
    // CONTROL BRAE_CONTROL_KLOWRE_FILE_VALUE=1: the wall k held at the file's value -- deliberately wrong
    void DeviceSimpleSolver::updateKLowReWall(DeviceBuffer<scalar>* stored)
    {
        const int n = static_cast<int>(kLowReFace_.size());
        if (n == 0)
        {
            return;
        }
        static const bool fileValue = std::getenv("BRAE_CONTROL_KLOWRE_FILE_VALUE") != nullptr;
        if (fileValue)
        {
            static bool said = false;
            if (!said)
            {
                std::printf("  *** CONTROL MODE: kLowReWallFunction holds the file's value. This run is deliberately "
                            "wrong. ***\n");
                said = true;
            }
            return;
        }
        if (compressible_ && nuWallBnd_.size() != dbK_.refValue.size())
        {
            throw std::runtime_error("brae: kLowReWallFunction needs nu at every boundary face on a compressible case; "
                                     "the solver holds " + std::to_string(nuWallBnd_.size()) + " for "
                                     + std::to_string(dbK_.refValue.size()));
        }
        const bool st = stored && stored->size() == dbK_.refValue.size();
        kLowReWallKernel<<<nBlocks(n), TPB>>>(n,
                                              kLowReFace_.data(),
                                              kLowReCo_.data(),
                                              kLowReY_.data(),
                                              dbK_.faceCell.data(),
                                              dk_.data(),
                                              ctl_.nu,
                                              compressible_ ? nuWallBnd_.data() : nullptr,
                                              dbK_.refValue.data(),
                                              st ? stored->data() : nullptr);
        cudaCheck(cudaGetLastError(), "kLowReWall");
    }

    // nutkRoughWallFunction::calcNut on its faces (nutkRoughWallFunctionFvPatchScalarField.C:58-127), over the k-based wall
    // nut the branch made there: limited to [0.5, 2] times max(the patch's previous nut, nu_w), the previous nut being the
    // last evaluation's (dnutBndWall_), or the file's value before the first (nutBndFile_), as validate()'s correctNut meets
    // it. This runs once per correctNut, where boundaryNuEff is evaluated at OpenFOAM's points (refreshNutBoundary).
    // CONTROL BRAE_CONTROL_NUTK_ROUGH_NO_HISTORY=1: each evaluation limited against the file's value -- deliberately wrong
    void DeviceSimpleSolver::applyNutkRoughWall(DeviceBuffer<scalar>& nutBnd)
    {
        const int n = static_cast<int>(nutkRoughFace_.size());
        if (n == 0)
        {
            return;
        }
        static const bool noHistory = std::getenv("BRAE_CONTROL_NUTK_ROUGH_NO_HISTORY") != nullptr;
        if (noHistory)
        {
            static bool said = false;
            if (!said)
            {
                std::printf("  *** CONTROL MODE: nutkRoughWallFunction limited against the file's nut at every "
                            "evaluation. This run is deliberately wrong. ***\n");
                said = true;
            }
        }
        const bool first = dnutBndWall_.size() != nutBnd.size();
        const DeviceBuffer<scalar>& prev = (first || noHistory) ? nutBndFile_ : dnutBndWall_;
        if (prev.size() != nutBnd.size())
        {
            throw std::runtime_error("brae: nutkRoughWallFunction's previous wall nut holds " + std::to_string(prev.size())
                                     + " values for " + std::to_string(nutBnd.size()) + " boundary faces.");
        }
        if (compressible_ && nuWallBnd_.size() != nutBnd.size())
        {
            throw std::runtime_error("brae: nutkRoughWallFunction needs nu at every boundary face on a compressible case.");
        }
        nutkRoughWallKernel<<<nBlocks(n), TPB>>>(n,
                                                 nutkRoughFace_.data(),
                                                 nutkRoughCo_.data(),
                                                 bndY_.data(),
                                                 dbK_.faceCell.data(),
                                                 dk_.data(),
                                                 ctl_.nu,
                                                 compressible_ ? nuWallBnd_.data() : nullptr,
                                                 prev.data(),
                                                 nutBnd.data());
        cudaCheck(cudaGetLastError(), "nutkRoughWall");
    }
