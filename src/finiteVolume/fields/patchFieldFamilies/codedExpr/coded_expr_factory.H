// makePatchFieldImpl (fv_patch_field.cuh), family codedExpr:
//     codedMixed, exprFixedValue, exprMixed
// A fragment of the factory's body, included there once at its place in the chain of branches; the chain
// is first-match, so its order is the factory's. It uses the function's parameters and the locals
// declared before it, and is not a header of its own.

    // codedMixed: OpenFOAM's dictionary constructor is mixed's (codedMixedFvPatchField.C:160-187, parent_bctype(p, iF,
    // dict)), which REQUIRES refValue, refGradient and valueFraction, does not read `value`, and evaluates the blend at
    // once (mixedFvPatchField.C:33-77 readMixedEntries with MUST_READ, :113-137). The snippet then runs at every
    // updateCoeffs on the three as they stand (the NVRTC kernel, device_coded_bc.cu), so they are the patch's state
    // from the start. This seeded the patch from `value` with a valueFraction of 0.5 and no refGradient, which the first
    // update overwrote only where the snippet set all three. CONTROL BRAE_CONTROL_CODED_MIXED_VALUE_SEED=1: that seed.
    if (d.type == "codedMixed")
    {
        static const bool valueSeed = std::getenv("BRAE_CONTROL_CODED_MIXED_VALUE_SEED") != nullptr;
        if (valueSeed)
        {
            return std::make_unique<MixedPatchField<T>>(p, d.valueUniform, d.uniformValue, d.values, false);
        }
        if (!d.hasRefValue || !d.hasGradient || !d.hasValueFraction)
        {
            std::string missing;
            if (!d.hasRefValue) missing += " 'refValue'";
            if (!d.hasGradient) missing += " 'refGradient'";
            if (!d.hasValueFraction) missing += " 'valueFraction'";
            throw std::runtime_error("brae: codedMixed patch " + p.name + ": required entries" + missing + " missing "
                                     "(mixedFvPatchField.C:55-69, readMixedEntries).");
        }
        auto mp = std::make_unique<MixedPatchField<T>>(p, d.refValueUniform, d.refValueUniformValue, d.refValues,
                                                      /*velocitySign*/ true);
        std::vector<scalar> f(static_cast<std::size_t>(p.size), d.vfUniform ? d.vfUniformValue : scalar(0));
        if (!d.vfUniform)
        {
            for (std::size_t i = 0; i < f.size() && i < d.vfValues.size(); ++i)
            {
                f[i] = d.vfValues[i];
            }
        }
        mp->setValueFraction(std::move(f));
        std::vector<T> g(static_cast<std::size_t>(p.size), d.gradientUniform ? d.gradientUniformValue : T{});
        if (!d.gradientUniform)
        {
            for (std::size_t i = 0; i < g.size() && i < d.gradientValues.size(); ++i)
            {
                g[i] = d.gradientValues[i];
            }
        }
        mp->setRefGrad(std::move(g));
        return mp;
    }
    // exprFixedValue and exprMixed (exprFixedValueFvPatchField.C:80-149, exprMixedFvPatchField.C:83-247): fixedValue's and
    // mixed's patches, from the file, which DeviceSimpleSolver::evaluateExprBCs moves at every update from the expressions
    // (setupExprBCs reads them and refuses what it does not carry, `value` absent included)
    if (d.type == "exprFixedValue" || d.type == "exprMixed")
    {
        if (!patchExpressionsEvaluated())
        {
            throw std::runtime_error("brae: unsupported BC type '" + d.type + "' on patch " + p.name + ": this solver does "
                                     "not evaluate patch expressions at each update (exprFixedValueFvPatchField.C:187-223, "
                                     "exprMixedFvPatchField.C:285-383); simpleFoam, pimpleFoam and rhoSimpleFoam do, on p, "
                                     "k|nuTilda and epsilon|omega. Refusing rather than hold the patch at its file value.");
        }
        builtExprPatches().emplace_back(d.sourcePath, p.name);
        if (d.type == "exprFixedValue")
        {
            if (!d.hasValue)
            {
                throw std::runtime_error("brae: exprFixedValue patch " + p.name + " has no `value`: OpenFOAM starts from "
                                         "the patch internal field (exprFixedValueFvPatchField.C:130-139), which brae does "
                                         "not carry");
            }
            return std::make_unique<FixedValuePatchField<T>>(p, d.valueUniform, d.uniformValue, d.values);
        }
        // refValue, else `value` (exprMixedFvPatchField.C:181-206); refGradient, else Zero (:209-219); valueFraction, else
        // 1 (:221-228); then mixed's evaluate (:236-246), as MixedPatchField's
        std::unique_ptr<MixedPatchField<T>> mp;
        if (d.hasRefValue)
        {
            mp = std::make_unique<MixedPatchField<T>>(p, d.refValueUniform, d.refValueUniformValue, d.refValues,
                                                     /*velocitySign*/ true);
        }
        else if (d.hasValue)
        {
            mp = std::make_unique<MixedPatchField<T>>(p, d.valueUniform, d.uniformValue, d.values, /*velocitySign*/ true);
        }
        else
        {
            throw std::runtime_error("brae: exprMixed patch " + p.name + " has no `refValue` or `value`: OpenFOAM starts "
                                     "from the patch internal field (exprMixedFvPatchField.C:192-206), which brae does not "
                                     "carry");
        }
        std::vector<scalar> f(static_cast<std::size_t>(p.size), scalar(1));
        if (d.hasValueFraction)
        {
            for (std::size_t i = 0; i < f.size(); ++i)
            {
                f[i] = d.vfUniform ? d.vfUniformValue : (i < d.vfValues.size() ? d.vfValues[i] : scalar(0));
            }
        }
        mp->setValueFraction(std::move(f));
        std::vector<T> g(static_cast<std::size_t>(p.size), T{});
        if (d.hasGradient)
        {
            for (std::size_t i = 0; i < g.size(); ++i)
            {
                g[i] = d.gradientUniform ? d.gradientUniformValue
                                         : (i < d.gradientValues.size() ? d.gradientValues[i] : T{});
            }
        }
        mp->setRefGrad(std::move(g));
        return mp;
    }
