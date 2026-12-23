// makePatchFieldImpl (fv_patch_field.cuh), family pressure:
//     the p0 forms totalPressure and uniformTotalPressure refuse
// A fragment of the factory's body, included there once at its place in the chain of branches; the chain
// is first-match, so its order is the factory's. It uses the function's parameters and the locals
// declared before it, and is not a header of its own.

    // totalPressure's p0 is a scalarField (totalPressureFvPatchScalarField.C:67), and OpenFOAM's Field reader takes
    // `uniform` or `nonuniform` and stops on anything else (Field.C:221-265). The reader takes a Function1's forms for
    // uniformTotalPressure, whose p0 is one; on totalPressure they ran a case OpenFOAM refuses (interFoam built the
    // patch at a table's first value and never ramped it). prghTotalPressure refuses the same below.
    if (d.type == "totalPressure" && d.hasP0 && d.totalRefKey != "p0")
    {
        throw std::runtime_error(
            "brae: patch " + p.name + " is totalPressure with a `p0` that is not `uniform` or `nonuniform`. OpenFOAM's "
            "totalPressure reads p0 as a field (totalPressureFvPatchScalarField.C:67) and stops on any other form "
            "(Field.C:221-265); a time-varying p0 is uniformTotalPressure's.");
    }
    // `table` is implemented (Function1::table + the solver's per-step p0 refresh), so it is not in
    // unsupportedFunction1 at all. Anything still recorded there -- polynomial, csvFile, expression --
    // is genuinely unevaluated and must stay named rather than silently frozen at its t=0 value.
    if ((d.type == "uniformTotalPressure" || d.type == "totalPressure") && !d.unsupportedFunction1.empty())
    {
        // Same rule as uniformFixedValue below: a time-varying p0 that brae cannot evaluate must be
        // named, not silently replaced by whatever `value` happens to hold -- that would run a
        // constant-pressure outlet where the case asked for a ramp.
        throw std::runtime_error(
            "brae: patch " + p.name + " is " + d.type + " with a non-constant p0 ('"
            + d.unsupportedFunction1 + "'). brae evaluates only `constant`/`uniform` Function1 entries, "
            "so the prescribed time variation would be lost. Replace p0 with a constant, or drive the "
            "case at fixed total pressure.");
    }
