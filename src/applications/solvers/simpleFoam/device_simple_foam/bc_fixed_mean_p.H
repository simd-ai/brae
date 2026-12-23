// fixedMean's updateCoeffs on p
// In place in device_simple_foam.cu, at namespace scope.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
    // fixedMean: the face values ARE the adjacent cell values, shifted (or scaled) so their area-weighted mean hits the
    // prescribed one (fixedMeanFvPatchField.C:99-126). That is a patch-wide reduction, so the small per-boundary-face
    // gather comes back to the host and the sum is done there -- the whole cell field never moves.
    void DeviceSimpleSolver::updateFixedMean()
    {
        DeviceBuffer<scalar> pin;
        deviceGatherPatchInternal(dbP_, dp_, pin);
        const std::vector<scalar> psi = pin.host();
        const std::vector<scalar> aSf = dbP_.magSf.host();
        std::vector<scalar> rv = dbP_.refValue.host();
        for (const auto& e : fixedMean_)
        {
            if (e.start < 0 || e.start + e.count > (label)psi.size())
            {
                continue;
            }
            applyFixedMean(e.meanValue, aSf.data() + e.start, psi.data() + e.start, e.count, rv.data() + e.start);
        }
        dbP_.refValue.copyFrom(rv);
    }
