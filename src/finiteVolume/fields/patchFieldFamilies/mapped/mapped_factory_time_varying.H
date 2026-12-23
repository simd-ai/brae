// makePatchFieldImpl (fv_patch_field.cuh), family mapped:
//     timeVaryingMappedFixedValue
// A fragment of the factory's body, included there once at its place in the chain of branches; the chain
// is first-match, so its order is the factory's. It uses the function's parameters and the locals
// declared before it, and is not a header of its own.

    if (d.type == "timeVaryingMappedFixedValue")   // boundaryData profile mapped (planar by default) -> fixedValue
    {
        // Keys the steady scope cannot honour were MARKED by the reader; refusing here names them.
        if (!d.mapUnsupported.empty())
            throw std::runtime_error(
                "brae: timeVaryingMappedFixedValue on patch '" + p.name + "' uses `" +
                d.mapUnsupported + "`, which brae's steady mapping does not implement "
                "(MappedFile.C carries the semantics). Refusing rather than mapping a different "
                "profile under the case's keys.");
        // filter engages only as the PAIR (MappedFile.C:79-83); either key alone is inert in OF too.
        if (d.mapFilterSweeps >= 1 && d.mapFilterRadius > 0.0)
            throw std::runtime_error(
                "brae: timeVaryingMappedFixedValue on patch '" + p.name + "' engages the "
                "filterRadius/filterSweeps smoothing pair, which brae does not implement.");
        if (d.hasMapData)
        {
            // the dictionary's `value`, the start-up value OpenFOAM keeps until the first update (see the class)
            std::vector<T> startValue;
            if (d.hasValue && d.valueUniform)
            {
                startValue.assign(static_cast<std::size_t>(p.size), d.uniformValue);
            }
            else if (d.hasValue && d.values.size() == static_cast<std::size_t>(p.size))
            {
                startValue = d.values;
            }
            auto tv = std::make_unique<TimeVaryingMappedPatchField<T>>(
                p, d.mapPoints, d.mapValues, d.mapMethodNearest, d.mapPerturb, d.hasMapOffset, d.mapOffsetValue,
                startValue, d.mapSetAverage, d.mapAverage);
            // more than one boundaryData time, on a field whose driver interpolates it at every update (the reader read
            // the table only there, timeVaryingMappedTableFields)
            if (!d.mapTimes.empty())
            {
                tv->setTimeTable(d.mapTimes, d.mapTimeValues, d.mapStartTime, d.mapTimeAverages);
            }
            return tv;
        }
        // No mapped data: OF would FATAL here (the `value` entry is only the initial field, not a substitute for
        // boundaryData). Throw rather than silently degrade to fixedValue/zeroGradient -- masks a misconfigured case.
        throw std::runtime_error("brae: timeVaryingMappedFixedValue on patch '" + p.name +
            "' has no boundaryData (constant/boundaryData/" + p.name + "); OF requires it -- not falling back silently");
    }
