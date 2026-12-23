// surfaceNormalFixedValue's ramp(t)
// In place in device_simple_foam.cu, at namespace scope.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
    // surfaceNormalFixedValue's updateCoeffs: tvalues = refValue*nf, then tvalues *= ramp(t) (.C:155-166), on the
    // patch's faces of U's three refValue arrays. CONTROL BRAE_CONTROL_NORMAL_RAMP_FROZEN=1: held at the start time's
    // value, which is what the patch would be if nothing maintained it.
    void DeviceSimpleSolver::updateNormalRamps()
    {
        static const bool frozen = std::getenv("BRAE_CONTROL_NORMAL_RAMP_FROZEN") != nullptr;
        if (frozen)
        {
            return;
        }
        std::vector<scalar> rx = dbU_.comp[0].refValue.host();
        std::vector<scalar> ry = dbU_.comp[1].refValue.host();
        std::vector<scalar> rz = dbU_.comp[2].refValue.host();
        for (const NormalRamp& e : normalRamps_)
        {
            const scalar r = e.f.value(time_);
            for (label i = 0; i < e.count; ++i)
            {
                const label f = e.start + i;
                if (f < 0 || f >= static_cast<label>(rx.size()) || i >= static_cast<label>(e.base.size()))
                {
                    continue;
                }
                const vector v = e.base[i] * r;
                rx[f] = v.x;
                ry[f] = v.y;
                rz[f] = v.z;
            }
        }
        dbU_.comp[0].refValue.copyFrom(rx);
        dbU_.comp[1].refValue.copyFrom(ry);
        dbU_.comp[2].refValue.copyFrom(rz);
    }
