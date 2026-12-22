// makePatchFieldImpl (fv_patch_field.cuh), family basic:
//     noSlip, zeroGradient, fixedInternalValue
// A fragment of the factory's body, included there once at its place in the chain of branches; the chain
// is first-match, so its order is the factory's. It uses the function's parameters and the locals
// declared before it, and is not a header of its own.

    if (d.type == "noSlip")          return std::make_unique<NoSlipPatchField<T>>(p);
    if (d.type == "zeroGradient")    return std::make_unique<ZeroGradientPatchField<T>>(p);
    if (d.type == "fixedInternalValue")
    {
        return std::make_unique<FixedInternalValuePatchField<T>>(p);
    }
