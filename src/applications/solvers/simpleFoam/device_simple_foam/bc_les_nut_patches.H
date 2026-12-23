// the LES closures' calculated nut patches
// In place in device_simple_foam.cu, at namespace scope.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
    void DeviceSimpleSolver::lesCalculatedNut(
        const DeviceBuffer<scalar>& gradU,
        const DeviceBuffer<scalar>* const* UbStored)
    {
        const int nB = dbU_.comp[0].n;
        if (nB == 0)
        {
            return;
        }
        DeviceBuffer<scalar> gradB;
        deviceBoundaryGradU(dm_, dbU_, Uk_[0], Uk_[1], Uk_[2], gradU, gradB, UbStored);
        DeviceBuffer<scalar> smallB;
        smallB.copyFrom(std::vector<scalar>(static_cast<std::size_t>(nB), scalar(1e-15)));   // SMALL, LESdelta's boundary
        if (ctl_.wale)
        {
            deviceWaleNut(nB, gradB, smallB, ctl_.waleCoeffs, lesNutCalcB_, &smallB);
        }
        else
        {
            deviceSmagorinskyNut(nB, gradB, smallB, ctl_.smagCoeffs, lesNutCalcB_, &smallB);
        }
    }
