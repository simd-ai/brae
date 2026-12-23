// makePatchFieldImpl (fv_patch_field.cuh), family function1:
//     the Function1 forms refused (uniformFixedValue, the generic family, fixedProfile)
// A fragment of the factory's body, included there once at its place in the chain of branches; the chain
// is first-match, so its order is the factory's. It uses the function's parameters and the locals
// declared before it, and is not a header of its own.

    if (d.type == "uniformFixedValue" && !d.unsupportedFunction1.empty())
    {
        // A non-constant uniformValue. Refusing rather than falling back to whatever `value` happens to
        // be present, which would look like a converged run at the wrong boundary value. "table" is also the mark the
        // reader leaves on any form it parsed into uniformValueTable (a sine, a scale, a tableFile, ...) for the drivers
        // that evaluate it at every update to clear: the refusal names the parsed form, not the mark
        const std::string form = d.hasUniformValueTable && d.unsupportedFunction1 == "table"
                                     ? std::string(d.uniformValueTable.typeName())
                                     : d.unsupportedFunction1;
        throw std::runtime_error(
            "brae: patch " + p.name + " has uniformFixedValue with a non-constant uniformValue ('" + form
            + "'), which this solver does not evaluate at every update. Running would silently substitute the patch's "
            "`value` entry, so it is refused. Replace it with a constant, or use codedFixedValue.");
    }
    // THE GENERIC FAMILY (U14) in a form brae does not evaluate. Its constant forms never get here: the reader gives
    // them their base class's type (foam_field_reader.cuh, finishGenericEntry), which they are exactly at every time.
    // A table, polynomial, sine, ... of time is a condition each driver would have to re-evaluate at every
    // updateCoeffs, and none does: refused by name rather than frozen at one value
    if (d.type == "uniformFixedGradient" || d.type == "uniformInletOutlet" || d.type == "uniformMixed"
     || d.type == "scaledFixedValue")
    {
        throw std::runtime_error(
            "brae: patch " + p.name + " is " + d.type + " with `" + d.unsupportedFunction1 + "`. brae evaluates this "
            "condition's Function1s in their constant forms only (constant, uniform, a bare value, a nonuniform list "
            "where OpenFOAM takes a PatchFunction1), and a scaledFixedValue's refValue as a plain fixedValue; a form "
            "that varies would be frozen at one value, so it is refused.");
    }
    // fixedProfile reaches the factory under its own name only without a form brae evaluates (finishGenericEntry gives
    // a complete one fixedValue's type; the fixedValue branch builds it, makeFixedProfile)
    if (d.type == "fixedProfile")
    {
        throw std::runtime_error("brae: patch " + p.name + " is fixedProfile with `"
                                 + (d.unsupportedFunction1.empty() ? std::string("an incomplete entry")
                                                                   : d.unsupportedFunction1)
                                 + "`; brae evaluates a `table` or a `polynomial` profile, with `direction` and "
                                 "`origin` (both required, fixedProfileFvPatchField.C:72-74).");
    }
