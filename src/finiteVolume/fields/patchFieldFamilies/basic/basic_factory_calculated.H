// makePatchFieldImpl (fv_patch_field.cuh), family basic:
//     cellMotion, calculated, extrapolatedCalculated
// A fragment of the factory's body, included there once at its place in the chain of branches; the chain
// is first-match, so its order is the factory's. It uses the function's parameters and the locals
// declared before it, and is not a header of its own.

    // cellMotion (OF cellMotionFvPatchField): the CELL-motion counterpart of a prescribed point motion.
    // It holds the value the motion solver put there, so as a boundary condition it is a fixedValue --
    // which is what OF's cellMotionBoundaryTypes maps a fixed point motion to. Appears in a written
    // cellMotionU<Cmpt> field, which a restart reads back.
    if (d.type == "cellMotion")      return std::make_unique<FixedValuePatchField<T>>(p, d.valueUniform, d.uniformValue, d.values);
    if (d.type == "calculated")      return std::make_unique<CalculatedPatchField<T>>(p, d.valueUniform, d.uniformValue, d.values);
    if (d.type == "extrapolatedCalculated")
    {
        return std::make_unique<ExtrapolatedCalculatedPatchField<T>>(p);
    }
