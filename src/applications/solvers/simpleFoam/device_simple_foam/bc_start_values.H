// the start-from-value patches' first update and release
// In place in device_simple_foam.cu, at namespace scope.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
    // a held patch's first update (fvPatchField::startHeldToEvaluate): updateCoeffs sets refGrad, refValue and
    // valueFraction from the case's constants (uniformFixedGradientFvPatchField.C:131-151, uniformMixedFvPatchField.C
    // :174-216); the value stays the file's until releaseHeldStart. CONTROL BRAE_CONTROL_START_VALUE_EVALUATED=1 holds
    // nothing (the patches' startFromValue does not start)
    void DeviceSimpleSolver::holdStartUpdate(int field)
    {
        if (field > 1 || !heldStartUpdatePending_[field])
        {
            return;
        }
        heldStartUpdatePending_[field] = false;
        const std::vector<label>& idx = heldStartIdx_[field];
        auto put = [&idx](DeviceBuffer<scalar>& buf, const std::vector<scalar>& v)
        {
            std::vector<scalar> h = buf.host();
            for (std::size_t i = 0; i < idx.size(); ++i)
            {
                h[static_cast<std::size_t>(idx[i])] = v[i];
            }
            buf.copyFrom(h);
        };
        const int nComp = field == 0 ? 3 : 1;
        for (int c = 0; c < nComp; ++c)
        {
            DeviceBoundary& db = field == 0 ? dbU_.comp[c] : dbP_;
            put(db.refGrad, heldStartGrad_[field][c]);
            put(db.refValue, heldStartRef_[field][c]);
            put(db.valueFraction, heldStartFrac_[field][c]);
        }
    }

    // ...and its first evaluate, the field's correctBoundaryConditions after its solve (fvMatrix::solve) or, with no
    // momentum predictor, U's after the velocity correction: from here deviceBCValue evaluates the faces from the cells
    void DeviceSimpleSolver::releaseHeldStart(int field)
    {
        if (field > 1 || !heldStartValuePending_[field])
        {
            return;
        }
        holdStartUpdate(field);
        heldStartValuePending_[field] = false;
        const std::vector<label>& idx = heldStartIdx_[field];
        const int nComp = field == 0 ? 3 : 1;
        for (int c = 0; c < nComp; ++c)
        {
            DeviceBoundary& db = field == 0 ? dbU_.comp[c] : dbP_;
            std::vector<label> fr = db.ioFresh.host();
            for (const label j : idx)
            {
                fr[static_cast<std::size_t>(j)] = 0;
            }
            db.ioFresh.copyFrom(fr);
        }
    }

    void DeviceSimpleSolver::applyMappedStart(int field)
    {
        holdStartUpdate(field);
        if (!mappedStartPending_[field])
        {
            return;
        }
        mappedStartPending_[field] = false;
        const std::vector<label>& idx = mappedStartIdx_[field];
        auto put = [&idx](DeviceBuffer<scalar>& buf, const std::vector<scalar>& v)
        {
            if (buf.size() == 0)
            {
                return;
            }
            std::vector<scalar> h = buf.host();
            for (std::size_t i = 0; i < idx.size(); ++i)
            {
                h[static_cast<std::size_t>(idx[i])] = v[i];
            }
            buf.copyFrom(h);
        };
        if (field == 0)
        {
            for (int c = 0; c < 3; ++c)
            {
                put(dbU_.comp[c].refValue, mappedStartVal_[0][c]);
                put(UbStored_[c], mappedStartVal_[0][c]);
            }
        }
        else if (field == 1)
        {
            put(dbP_.refValue, mappedStartVal_[1][0]);
            put(pbStored_, mappedStartVal_[1][0]);
        }
        else
        {
            put(field == 2 ? dbK_.refValue : dbEps_.refValue, mappedStartVal_[field][0]);
        }
    }
