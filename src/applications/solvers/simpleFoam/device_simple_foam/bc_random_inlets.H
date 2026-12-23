// the digital-filter, DFSEM and turbulentInlet inlets' per-step value
// In place in device_simple_foam.cu, at namespace scope.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
    void DeviceSimpleSolver::updateDfmInlets()
    {
        // the clock: a steady driver's iteration (setSteadyInletClock), else pimpleStep's step
        const long index = steadyInletClock_ ? steadyInletIndex_ : timeIndex_;
        const scalar dt = steadyInletClock_ ? steadyInletDeltaT_ : deltaT_;
        if (index < 0)
        {
            throw std::runtime_error("brae: a digital-filter inlet reached its update with no time index set (setTimeIndex)");
        }
        for (DfmInlet& in : dfm_)
        {
            if (in.lastIndex == index)
            {
                continue;
            }
            // curTimeIndex_ == -1: initialisePatch() first (turbulentDigitalFilterInletFvPatchField.C:383-386), with the
            // deltaT of the step that asks
            if (!in.gen->initialised())
            {
                in.gen->initialise(in.data, dt);
            }
            const std::vector<vector> v = in.gen->values(dt, dfmAdjustTimeStep_);
            std::vector<scalar> c(static_cast<std::size_t>(in.count));
            for (int k = 0; k < 3; ++k)
            {
                for (label i = 0; i < in.count; ++i)
                {
                    const vector& u = v[static_cast<std::size_t>(i)];
                    c[static_cast<std::size_t>(i)] = k == 0 ? u.x : (k == 1 ? u.y : u.z);
                }
                cudaCheck(cudaMemcpy(dbU_.comp[k].refValue.data() + in.offset, c.data(),
                                     static_cast<std::size_t>(in.count)*sizeof(scalar), cudaMemcpyHostToDevice),
                          "digital-filter inlet values");
            }
            in.lastIndex = index;
        }
        // the DFSEM inlets: the first draw seeds the eddies (initialisePatch, initialiseEddyBox, initialiseEddies), each
        // new time index convects them by the step's deltaT and sums their fluctuations
        for (DfsemInlet& in : dfsem_)
        {
            if (in.lastIndex == index)
            {
                continue;
            }
            if (!in.gen->initialised())
            {
                in.gen->initialise(in.data);
            }
            const std::vector<vector> v = in.gen->values(dt);
            std::vector<scalar> c(static_cast<std::size_t>(in.count));
            for (int k = 0; k < 3; ++k)
            {
                for (label i = 0; i < in.count; ++i)
                {
                    const vector& u = v[static_cast<std::size_t>(i)];
                    c[static_cast<std::size_t>(i)] = k == 0 ? u.x : (k == 1 ? u.y : u.z);
                }
                cudaCheck(cudaMemcpy(dbU_.comp[k].refValue.data() + in.offset, c.data(),
                                     static_cast<std::size_t>(in.count)*sizeof(scalar), cudaMemcpyHostToDevice),
                          "DFSEM inlet values");
            }
            in.lastIndex = index;
        }
        // the turbulentInlet patches: updateCoeffs once a time index (turbulentInletFvPatchField.C:116-152), from the value
        // each holds -- the last step's, on the first the file's
        for (TurbInlet& in : turbInlet_)
        {
            if (!in.state->update(index, in.value))
            {
                continue;
            }
            std::vector<scalar> c(static_cast<std::size_t>(in.count));
            for (int k = 0; k < 3; ++k)
            {
                for (label i = 0; i < in.count; ++i)
                {
                    const vector& u = in.value[static_cast<std::size_t>(i)];
                    c[static_cast<std::size_t>(i)] = k == 0 ? u.x : (k == 1 ? u.y : u.z);
                }
                cudaCheck(cudaMemcpy(dbU_.comp[k].refValue.data() + in.offset, c.data(),
                                     static_cast<std::size_t>(in.count)*sizeof(scalar), cudaMemcpyHostToDevice),
                          "turbulentInlet values");
            }
        }
    }
