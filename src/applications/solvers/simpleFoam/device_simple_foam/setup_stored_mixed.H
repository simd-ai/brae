// set-up: the mixed patches with stored values (freestream family, advective)
// In place in device_simple_foam.cu, inside DeviceSimpleSolver::DeviceSimpleSolver.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
        // any freestreamVelocity/Pressure (mixed) far-field patch present -> run the per-step valueFraction update.
        // A wedge also reports category 5 and must NOT count: its valueFraction is geometry, not a flux sign
        // (see the mixedMask comment in buildDeviceVectorBoundary), so a purely axisymmetric case has no
        // per-step valueFraction to update at all. Nor does directionMixed, whose valueFraction is the file's, and
        // whose HbyA constraint is taken by its own mask (dmixFaceU_)
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            if ((U.boundary[pi]->bcCategory() == 5 && !U.boundary[pi]->wedgeFaceT()
                 && !dynamic_cast<const DirectionMixedPatchField*>(U.boundary[pi].get()))
             || p.boundary[pi]->bcCategory() == 5)
            {
                hasMixed_ = true;
                break;
            }
        // the freestream family's stored Up, as read: OpenFOAM's mixed constructor keeps the file's `value`
        // (freestreamVelocityFvPatchVectorField.C:55-58) and so does the host field (MixedPatchField), so a
        // start from a written state -- potentialFoam's, or a restart -- begins with OpenFOAM's own Up
        static const bool reevaluateFreestream = std::getenv("BRAE_CONTROL_FREESTREAM_REEVALUATE") != nullptr;
        if (hasMixed_ && !reevaluateFreestream)
        {
            std::vector<scalar> ub[3];
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                const std::vector<vector>& v = U.boundary[pi]->value();
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    // an `empty` patch holds no values; its faces are never in the freestream mask
                    const vector u = static_cast<std::size_t>(i) < v.size() ? v[static_cast<std::size_t>(i)] : vector{0, 0, 0};
                    ub[0].push_back(u.x);
                    ub[1].push_back(u.y);
                    ub[2].push_back(u.z);
                }
            }
            if (static_cast<int>(ub[0].size()) != dbU_.comp[0].n)
                throw std::runtime_error("brae: U's stored patch values do not span the device boundary ("
                                         + std::to_string(ub[0].size()) + " faces against "
                                         + std::to_string(dbU_.comp[0].n) + ")");
            for (int k = 0; k < 3; ++k) UbStored_[k].copyFrom(ub[k]);
            std::vector<scalar> pb;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type)) continue;
                const std::vector<scalar>& v = p.boundary[pi]->value();
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    // an `empty` patch holds no values; its faces are never in the freestream mask
                    pb.push_back(static_cast<std::size_t>(i) < v.size() ? v[static_cast<std::size_t>(i)] : scalar(0));
                }
            }
            if (static_cast<int>(pb.size()) != dbP_.n)
                throw std::runtime_error("brae: p's stored patch values do not span the device boundary");
            pbStored_.copyFrom(pb);
        }
        // ADVECTIVE U patches: which faces, and each patch's lInf and fieldInf, on the layout of the stored values above. Their
        // refValue and valueFraction are rebuilt by updateAdvective at every updateCoeffs OpenFOAM runs (the momentum
        // assembly and the evaluates after it); the construction state the device builder took from the host field is
        // the dictionary constructor's (AdvectivePatchField).
        {
            std::vector<label> am;
            std::vector<scalar> al;
            std::vector<scalar> as;
            std::vector<scalar> af[3];
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                const auto* adv = dynamic_cast<const AdvectivePatchField<vector>*>(U.boundary[pi].get());
                if (adv)
                {
                    hasAdvective_ = true;
                }
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    // 2: acousticWaveTransmissive, its speed the constant advectiveSpeed (advectiveUpdateKernel)
                    am.push_back(adv ? (adv->constantSpeed() ? 2 : 1) : 0);
                    al.push_back(adv ? adv->lInf() : scalar(0));
                    as.push_back(adv ? adv->advectiveSpeed() : scalar(0));
                    af[0].push_back(adv ? adv->fieldInf().x : scalar(0));
                    af[1].push_back(adv ? adv->fieldInf().y : scalar(0));
                    af[2].push_back(adv ? adv->fieldInf().z : scalar(0));
                }
            }
            if (hasAdvective_)
            {
                if (static_cast<int>(am.size()) != dbU_.comp[0].n)
                {
                    throw std::runtime_error("brae: U's advective faces do not span the device boundary");
                }
                // the old-time patch values come from the stored ones, which the control below turns off
                if (!freestreamStored())
                {
                    throw std::runtime_error(
                        "brae: an advective U patch needs U's stored patch values, which BRAE_CONTROL_FREESTREAM_REEVALUATE "
                        "turns off. Refusing the combination.");
                }
                advMask_.copyFrom(am);
                advLInf_.copyFrom(al);
                advSpeed_.copyFrom(as);
                for (int k = 0; k < 3; ++k)
                {
                    advFInf_[k].copyFrom(af[k]);
                }
            }
        }
