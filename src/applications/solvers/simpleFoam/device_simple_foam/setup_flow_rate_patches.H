// set-up: U's flow-rate patches (swirlFlowRate, flow-rate outlets), the generic updates, PID, baffles
// In place in device_simple_foam.cu, inside DeviceSimpleSolver::DeviceSimpleSolver.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
        // U's swirlFlowRateInletVelocity patches (see updateSwirlFlowRateMassU)
        {
            std::vector<label> mask;
            std::vector<scalar> tk[3];
            std::vector<scalar> nk[3];
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                const auto* gi = dynamic_cast<const GeometricInletVelocityPatchField*>(U.boundary[pi].get());
                const bool swirl = gi && gi->kind() == GeometricInletKind::SwirlFlowRate;
                std::vector<vector> tang;
                std::vector<vector> normal;
                if (swirl)
                {
                    gi->swirlFlowRateTerms(tang, normal);
                    if (gi->thermoRho() && fvp[pi].size > 0)
                    {
                        FaceRange r;
                        r.start = static_cast<label>(mask.size());
                        r.count = fvp[pi].size;
                        swThermoRho_.push_back(r);
                    }
                }
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    const std::size_t f = static_cast<std::size_t>(i);
                    const vector t = swirl ? tang[f] : vector{0, 0, 0};
                    const vector nn = swirl ? normal[f] : vector{0, 0, 0};
                    mask.push_back(swirl ? 1 : 0);
                    tk[0].push_back(t.x);
                    tk[1].push_back(t.y);
                    tk[2].push_back(t.z);
                    nk[0].push_back(nn.x);
                    nk[1].push_back(nn.y);
                    nk[2].push_back(nn.z);
                }
                hasSwirlFlowRateU_ = hasSwirlFlowRateU_ || (swirl && fvp[pi].size > 0);
            }
            if (hasSwirlFlowRateU_)
            {
                swMask_.copyFrom(mask);
                for (int c = 0; c < 3; ++c)
                {
                    swTang_[c].copyFrom(tk[c]);
                    swNormal_[c].copyFrom(nk[c]);
                }
            }
        }
        // U's flow-rate outlets and extrapolated flowRateInletVelocity patches (see updateScaledProfileU)
        {
            std::vector<label> pStart;
            std::vector<label> pCount;
            std::vector<scalar> pSign;
            std::vector<scalar> pRate;
            std::vector<label> pInStart;
            std::vector<label> pInCount;
            std::vector<scalar> nk[3];
            std::vector<label> offsetOf(fvp.size(), -1);
            label offset = 0;
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                if (isCoupledInterfaceType(fvp[pi].type))
                {
                    continue;
                }
                offsetOf[pi] = offset;
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    nk[0].push_back(fvp[pi].nf[i].x);
                    nk[1].push_back(fvp[pi].nf[i].y);
                    nk[2].push_back(fvp[pi].nf[i].z);
                }
                offset += fvp[pi].size;
            }
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                const auto* sp = dynamic_cast<const ScaledProfileVelocityPatchField*>(U.boundary[pi].get());
                if (!sp || offsetOf[pi] < 0)
                {
                    continue;
                }
                label inStart = -1;
                label inCount = 0;
                if (sp->kind() == ScaledProfileKind::MatchedOutlet)
                {
                    std::size_t qi = fvp.size();
                    for (std::size_t q = 0; q < fvp.size(); ++q)
                    {
                        if (fvp[q].name == sp->inletPatch())
                        {
                            qi = q;
                        }
                    }
                    if (qi == fvp.size() || offsetOf[qi] < 0)
                    {
                        throw std::runtime_error("brae: matchedFlowRateOutletVelocity on patch " + fvp[pi].name
                                                 + " names inletPatch '" + sp->inletPatch() + "', which is not an "
                                                 "uncoupled patch of this mesh (OpenFOAM stops on a missing one, "
                                                 "matchedFlowRateOutletVelocityFvPatchVectorField.C:199-204)");
                    }
                    // the rate is read off the inlet's patch value, which the device holds in refValue for a fixedValue
                    // face and a valueFraction-1 mixed one
                    const int cat = U.boundary[qi]->bcCategory();
                    const bool readable = cat == 1 || cat == 9
                                       || dynamic_cast<const ScaledProfileVelocityPatchField*>(U.boundary[qi].get());
                    if (!readable)
                    {
                        throw std::runtime_error("brae: matchedFlowRateOutletVelocity on patch " + fvp[pi].name
                                                 + " matches inletPatch '" + sp->inletPatch() + "', whose condition "
                                                 "keeps its value where this driver does not read it; brae matches a "
                                                 "fixedValue-family inlet only");
                    }
                    inStart = offsetOf[qi];
                    inCount = fvp[qi].size;
                }
                pStart.push_back(offsetOf[pi]);
                pCount.push_back(fvp[pi].size);
                pSign.push_back(sp->sign());
                pRate.push_back(sp->rate());
                pInStart.push_back(inStart);
                pInCount.push_back(inCount);
                spName_.push_back(fvp[pi].name);
                spMass_.push_back(sp->mass() ? 1 : 0);
                spRhoFallback_.push_back(sp->rhoFallback());
                spMatched_.push_back(inStart >= 0 ? 1 : 0);
                if (sp->mass() && sp->densityField() == "thermo:rho")
                {
                    spThermoRho_.emplace_back(offsetOf[pi], fvp[pi].size);
                }
            }
            hasScaledProfileU_ = !pStart.empty();
            if (hasScaledProfileU_)
            {
                std::vector<label> faces(static_cast<std::size_t>(offset), 0);
                for (std::size_t k = 0; k < pStart.size(); ++k)
                {
                    for (label j = 0; j < pCount[k]; ++j)
                    {
                        faces[static_cast<std::size_t>(pStart[k] + j)] = 1;
                    }
                }
                spFaceU_.copyFrom(faces);
                spStart_.copyFrom(pStart);
                spCount_.copyFrom(pCount);
                spSign_.copyFrom(pSign);
                spRate_.copyFrom(pRate);
                spMassD_.copyFrom(spMass_);
                spRhoFallbackD_.copyFrom(spRhoFallback_);
                spInStart_.copyFrom(pInStart);
                spInCount_.copyFrom(pInCount);
                for (int c = 0; c < 3; ++c)
                {
                    spN_[c].copyFrom(nk[c]);
                }
            }
        }
        // fixedMean, fixedMeanOutletInlet, copiedFixedValue and directionMixed (setGenericUpdates)
        setGenericUpdates(fvp, U, p, k);
        // ...and pressurePIDControlInletVelocity (setPidControlU)
        setPidControlU(m, g, fvp, U);
        // ...and the opening baffles (setActiveBaffles)
        setActiveBaffles(g, fvp, U, cyclics);
