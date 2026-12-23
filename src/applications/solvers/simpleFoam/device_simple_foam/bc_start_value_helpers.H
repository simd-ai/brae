// the patches that start from the file's value: mapped starts, held uniformFixedGradient/uniformMixed
// In place in device_simple_foam.cu, at namespace scope.
// One translation unit with device_simple_foam.cu, not a header: tools/split/split_device_simple_foam.py made it.
    // the device boundary faces (uncoupled patches in order, the device boundary's layout) of `f`'s patches that start
    // from the file's value (fvPatchField::startFromValue: timeVaryingMappedFixedValue, uniformNormalFixedValue,
    // rotatingWallVelocity), and the values their first update gives, per component
    template <typename T>
    bool collectMappedStart(
        const GeometricField<T>& f,
        const std::vector<FvPatch>& fvp,
        std::vector<label>& idx,
        std::vector<scalar> (&vals)[3])
    {
        label off = 0;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type))
            {
                continue;
            }
            const fvPatchField<T>& pf = *f.boundary[pi];
            // a patch whose first update moves only its coefficients is held by holdStartFaces instead
            if (pf.startPending() && !pf.startHeldToEvaluate())
            {
                const std::vector<T>& mv = pf.firstUpdateValues();
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    idx.push_back(off + i);
                    for (int c = 0; c < (std::is_same<T, vector>::value ? 3 : 1); ++c)
                    {
                        vals[c].push_back(component(mv[static_cast<std::size_t>(i)], c));
                    }
                }
            }
            off += fvp[pi].size;
        }
        return !idx.empty();
    }

    // the device boundary faces (collectMappedStart's layout) of `f`'s patches that hold the file's value until the
    // field's first evaluate (fvPatchField::startHeldToEvaluate: uniformFixedGradient, uniformMixed). On the device their
    // value is stored (ioStored, returned by deviceBCValue while ioFresh is set) and their coefficients are zero, as the
    // base constructors OpenFOAM's dictionary constructors take leave them (fixedGradientFvPatchField.C:68-76,
    // mixedFvPatchField.C:97-110); the coefficients the case gives are kept per component for the first update
    template <typename T>
    bool holdStartFaces(
        const GeometricField<T>& f,
        const std::vector<FvPatch>& fvp,
        DeviceBoundary* const* comps,
        std::vector<label>& idx,
        std::vector<scalar> (&grad)[3],
        std::vector<scalar> (&ref)[3],
        std::vector<scalar> (&frac)[3])
    {
        constexpr int nComp = std::is_same<T, vector>::value ? 3 : 1;
        std::vector<scalar> held[3];
        label off = 0;
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type))
            {
                continue;
            }
            const fvPatchField<T>& pf = *f.boundary[pi];
            if (pf.startHeldToEvaluate())
            {
                const std::vector<T>& v = pf.value();
                if (v.size() != static_cast<std::size_t>(fvp[pi].size))
                {
                    throw std::runtime_error("brae: patch " + fvp[pi].name + " holds its file value with "
                                             + std::to_string(v.size()) + " values for "
                                             + std::to_string(fvp[pi].size) + " faces");
                }
                for (label i = 0; i < fvp[pi].size; ++i)
                {
                    idx.push_back(off + i);
                    for (int c = 0; c < nComp; ++c)
                    {
                        held[c].push_back(component(v[static_cast<std::size_t>(i)], c));
                    }
                }
            }
            off += fvp[pi].size;
        }
        if (idx.empty())
        {
            return false;
        }
        for (int c = 0; c < nComp; ++c)
        {
            DeviceBoundary& db = *comps[c];
            const std::size_t n = static_cast<std::size_t>(db.n);
            if (static_cast<std::size_t>(off) != n || db.refGrad.size() != n || db.refValue.size() != n
             || db.valueFraction.size() != n || db.ioStored.size() != n || db.ioFresh.size() != n)
            {
                throw std::runtime_error("brae: a held start value does not span the device boundary");
            }
            std::vector<scalar> g = db.refGrad.host();
            std::vector<scalar> r = db.refValue.host();
            std::vector<scalar> vf = db.valueFraction.host();
            std::vector<scalar> st = db.ioStored.host();
            std::vector<label> fr = db.ioFresh.host();
            for (std::size_t i = 0; i < idx.size(); ++i)
            {
                const std::size_t j = static_cast<std::size_t>(idx[i]);
                grad[c].push_back(g[j]);
                ref[c].push_back(r[j]);
                frac[c].push_back(vf[j]);
                g[j] = 0;
                r[j] = 0;
                vf[j] = 0;
                st[j] = held[c][i];
                fr[j] = 1;
            }
            db.refGrad.copyFrom(g);
            db.refValue.copyFrom(r);
            db.valueFraction.copyFrom(vf);
            db.ioStored.copyFrom(st);
            db.ioFresh.copyFrom(fr);
        }
        return true;
    }

    // a held start (fvPatchField::startHeldToEvaluate) on a field holdStartFaces is not run for: refused by name, rather
    // than evaluated from the start where OpenFOAM keeps the file's value
    template <typename T>
    void refuseHeldStart(
        const GeometricField<T>& f,
        const std::vector<FvPatch>& fvp,
        const std::string& field)
    {
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (f.boundary[pi]->startHeldToEvaluate())
            {
                throw std::runtime_error("brae: patch " + fvp[pi].name + " of " + field + " is uniformFixedGradient or "
                                         "uniformMixed with a `value`, which OpenFOAM keeps until " + field + "'s first "
                                         "evaluate (uniformFixedGradientFvPatchField.C:74-81, uniformMixedFvPatchField.C"
                                         ":111-118). This driver holds it on U and p only; refused rather than evaluated "
                                         "from the start. Leave the `value` entry out to start from the evaluate.");
            }
        }
    }
