// set-up of the generic updates: fixedMean, fixedMeanOutletInlet, copiedFixedValue, directionMixed
// In place in device_simple_foam.cu, at namespace scope.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
    // fixedMean and fixedMeanOutletInlet on U and p, copiedFixedValue on k, directionMixed on U: what the patch fields the
    // factory built for them carry, on the uncoupled boundary layout. p's two take updateFixedMean's entries (the pressure
    // assembly's update and p.relax()'s blend), and replace a driver's earlier setFixedMean with the same patches.
    void DeviceSimpleSolver::setGenericUpdates(
        const std::vector<FvPatch>& fvp,
        const GeometricField<vector>& U,
        const GeometricField<scalar>& p,
        const GeometricField<scalar>* k)
    {
        // a meanValue the factory did not hold (a Function1 other than a constant, or none): refused here, with the field,
        // in collectFixedMean's words (fan_pressure.cuh)
        const auto refuseUnheld = [&](
            const std::string& unheld,
            const std::string& type,
            const std::string& field,
            std::size_t pi)
        {
            if (unheld.empty())
            {
                return;
            }
            throw std::runtime_error(
                "brae: " + type + " on patch " + fvp[pi].name + " of " + field + " -- its `meanValue` is "
                + (unheld == "missing" ? std::string("missing") : "not a constant (`" + unheld + "`)")
                + ". brae holds a constant mean only (a value, `constant <value>` or `uniform <value>`); a time-varying "
                  "Function1 is not supported.");
        };
        std::vector<FixedMean> pMeans;
        std::vector<label> fixedFaces;
        std::vector<label> copiedFaces;
        std::vector<label> dmixFaces;
        label offset = 0;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type))
            {
                continue;
            }
            const label n = fvp[pi].size;
            const fvPatchField<vector>* u = U.boundary[pi].get();
            const auto* uMean = dynamic_cast<const FixedMeanPatchField<vector>*>(u);
            const auto* uMeanOi = dynamic_cast<const FixedMeanOutletInletPatchField<vector>*>(u);
            if (uMean || uMeanOi)
            {
                refuseUnheld(
                    uMean ? uMean->meanUnheld() : uMeanOi->meanUnheld(),
                    uMean ? "fixedMean" : "fixedMeanOutletInlet",
                    "U",
                    pi);
                FixedMeanU e;
                e.start = offset;
                e.count = n;
                e.meanValue = uMean ? uMean->meanValue() : uMeanOi->meanValue();
                fixedMeanU_.push_back(e);
            }
            fixedFaces.insert(fixedFaces.end(), static_cast<std::size_t>(n), uMean ? 1 : 0);
            hasFixedMeanFixedU_ = hasFixedMeanFixedU_ || (uMean && n > 0);
            const bool dmix = dynamic_cast<const DirectionMixedPatchField*>(u) != nullptr;
            dmixFaces.insert(dmixFaces.end(), static_cast<std::size_t>(n), dmix ? 1 : 0);
            hasDirectionMixedU_ = hasDirectionMixedU_ || (dmix && n > 0);
            const fvPatchField<scalar>* pp = p.boundary[pi].get();
            const auto* pMean = dynamic_cast<const FixedMeanPatchField<scalar>*>(pp);
            const auto* pMeanOi = dynamic_cast<const FixedMeanOutletInletPatchField<scalar>*>(pp);
            if (pMean || pMeanOi)
            {
                refuseUnheld(
                    pMean ? pMean->meanUnheld() : pMeanOi->meanUnheld(),
                    pMean ? "fixedMean" : "fixedMeanOutletInlet",
                    "p",
                    pi);
                FixedMean e;
                e.start = offset;
                e.count = n;
                e.meanValue = pMean ? pMean->meanValue() : pMeanOi->meanValue();
                pMeans.push_back(e);
            }
            const auto* kCopied = k ? dynamic_cast<const CopiedFixedValuePatchField*>(k->boundary[pi].get()) : nullptr;
            if (kCopied)
            {
                // the copy is made from nut's patch values as correctNut left them (nutBndAll_); no other source field
                // has its patch values at k's updateCoeffs here
                if (kCopied->sourceFieldName() != "nut" || !ctl_.turbulent || ctl_.les || ctl_.sa)
                {
                    throw std::runtime_error(
                        "brae: k patch '" + fvp[pi].name + "' is copiedFixedValue from `" + kCopied->sourceFieldName()
                        + "`; this solver copies nut's patch values into a k-epsilon or k-omega model's k only.");
                }
                hasCopiedK_ = hasCopiedK_ || n > 0;
            }
            copiedFaces.insert(copiedFaces.end(), static_cast<std::size_t>(n), kCopied ? 1 : 0);
            offset += n;
        }
        // CONTROL BRAE_CONTROL_FIXED_MEAN_P_FROZEN=1: p's fixedMean and fixedMeanOutletInlet left at the file's value
        static const bool pFrozen = std::getenv("BRAE_CONTROL_FIXED_MEAN_P_FROZEN") != nullptr;
        if (!pMeans.empty())
        {
            fixedMean_ = pFrozen ? std::vector<FixedMean>() : pMeans;
        }
        if (hasFixedMeanFixedU_)
        {
            fmFixedFaceU_.copyFrom(fixedFaces);
        }
        if (hasCopiedK_)
        {
            copiedFaceK_.copyFrom(copiedFaces);
        }
        if (hasDirectionMixedU_)
        {
            dmixFaceU_.copyFrom(dmixFaces);
        }
        // fixedShearStress and fluxCorrectedVelocity on U
        std::vector<label> fssFaces;
        std::vector<label> fcFaces;
        std::vector<scalar> fcStart[3];
        bool anyFss = false;
        offset = 0;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type))
            {
                continue;
            }
            const label n = fvp[pi].size;
            const auto* fss = dynamic_cast<const FixedShearStressPatchField*>(U.boundary[pi].get());
            if (fss && n > 0)
            {
                FixedShearStressU e;
                e.name = fvp[pi].name;
                e.start = offset;
                e.count = n;
                e.tau0 = fss->tau0();
                fixedShearU_.push_back(e);
                anyFss = true;
            }
            const auto* fc = dynamic_cast<const FluxCorrectedVelocityPatchField*>(U.boundary[pi].get());
            hasFluxCorrectedU_ = hasFluxCorrectedU_ || (fc && n > 0);
            const std::vector<vector>& v = U.boundary[pi]->value();
            for (label i = 0; i < n; ++i)
            {
                fssDeltaCoeffs_.push_back(fvp[pi].deltaCoeffs[i]);
                fssFaces.push_back(fss ? 1 : 0);
                fcFaces.push_back(fc ? 1 : 0);
                // the zeroGradient constructor's value, the cells' (fluxCorrectedVelocityFvPatchVectorField.C:68-78)
                const vector u = (fc && static_cast<std::size_t>(i) < v.size()) ? v[static_cast<std::size_t>(i)]
                                                                                 : vector{0, 0, 0};
                fcStart[0].push_back(u.x);
                fcStart[1].push_back(u.y);
                fcStart[2].push_back(u.z);
            }
            offset += n;
        }
        if (!anyFss)
        {
            fssDeltaCoeffs_.clear();
        }
        if (anyFss)
        {
            fssFaceU_.copyFrom(fssFaces);
            // nuEff(patchi) is the model's: Maxwell's nu0 = nu + nuM is not what the patch reads, and no gate holds it
            if (ctl_.maxwell)
            {
                throw std::runtime_error("brae: a fixedShearStress U patch under the Maxwell model: its nuEff on the patch "
                                         "is not formed here. Refusing rather than use another viscosity.");
            }
        }
        if (hasFluxCorrectedU_)
        {
            // ZDES's shielding forms grad(|curl U|) on the boundary from (U_b - U_c)*deltaCoeffs (device_spalart.cu), which
            // on this class's faces is not its zero snGrad; the calculated-nut kernels are handed the values that give it
            // (fluxCorrectedSnGradValuesU), this one is not
            if (ctl_.sa && ctl_.saCoeffs.zdes)
            {
                throw std::runtime_error("brae: a fluxCorrectedVelocity U patch under SpalartAllmaras ZDES: the shielding's "
                                         "boundary curl would read the stored value's normal component as a gradient. "
                                         "Refusing rather than use another snGrad.");
            }
            fcMaskU_.copyFrom(fcFaces);
            // the stored value is returned by every evaluation of U's boundary while ioFresh is set
            // (device_boundary_assembly.cu, bcValueKernel); no other update clears ioFresh on these faces
            for (int k = 0; k < 3; ++k)
            {
                DeviceBoundary& db = dbU_.comp[k];
                const std::size_t nb = static_cast<std::size_t>(db.n);
                if (fcFaces.size() != nb || db.ioStored.size() != nb || db.ioFresh.size() != nb)
                {
                    throw std::runtime_error("brae: a fluxCorrectedVelocity U patch does not span U's device boundary");
                }
                std::vector<scalar> st = db.ioStored.host();
                std::vector<label> fr = db.ioFresh.host();
                for (std::size_t i = 0; i < nb; ++i)
                {
                    if (fcFaces[i])
                    {
                        if (fr[i])
                        {
                            throw std::runtime_error("brae: a fluxCorrectedVelocity U face already holds a stored value");
                        }
                        st[i] = fcStart[k][i];
                        fr[i] = 1;
                    }
                }
                db.ioStored.copyFrom(st);
                db.ioFresh.copyFrom(fr);
            }
        }
    }
