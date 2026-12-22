// makePatchFieldImpl (fv_patch_field.cuh), family pressureVelocity:
//     pressureInletOutletVelocity
// A fragment of the factory's body, included there once at its place in the chain of branches; the chain
// is first-match, so its order is the factory's. It uses the function's parameters and the locals
// declared before it, and is not a header of its own.

    // pressureInletOutletVelocity (directionMixed): device recomputes the inflow normal-projection each step (cat 6).
    if (d.type == "pressureInletOutletVelocity")
        return std::make_unique<PressureInletOutletVelocityPatchField<T>>(p, d.valueUniform, d.uniformValue, d.values);
