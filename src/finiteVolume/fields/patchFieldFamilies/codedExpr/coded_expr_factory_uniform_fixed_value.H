// makePatchFieldImpl (fv_patch_field.cuh), family codedExpr:
//     uniformFixedValue with an expression uniformValue
// A fragment of the factory's body, included there once at its place in the chain of branches; the chain
// is first-match, so its order is the factory's. It uses the function's parameters and the locals
// declared before it, and is not a header of its own.

    if (d.type == "uniformFixedValue" && d.hasPatchExpr)
    {
        if constexpr (std::is_same<T, scalar>::value)
        {
            if (!d.hasValue)
                throw std::runtime_error(
                    "brae: patch " + p.name + " has uniformFixedValue with an `expression` uniformValue and "
                    "no `value` entry. OpenFOAM evaluates the expression at construction there "
                    "(uniformFixedValueFvPatchField.C: extrapolateInternal, evaluate) over fields brae has "
                    "not built yet; refusing rather than seeding the patch with something else.");
            return std::make_unique<UniformFixedValueExprPatchField<T>>(
                p, d.valueUniform, d.uniformValue, d.values, d.patchExpr);
        }
        else
        {
            throw std::runtime_error(
                "brae: patch " + p.name + " has uniformFixedValue with an `expression` uniformValue on a "
                "non-scalar field. brae's expression evaluator carries vectors no further than mag(); "
                "refusing rather than substituting the patch's `value` entry.");
        }
    }
