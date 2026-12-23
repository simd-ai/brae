// makePatchFieldImpl (fv_patch_field.cuh), family inletOutlet:
//     a time-varying atmBoundaryLayer entry, refused
// A fragment of the factory's body, included there once at its place in the chain of branches; the chain
// is first-match, so its order is the factory's. It uses the function's parameters and the locals
// declared before it, and is not a header of its own.

    if (d.hasABL && !d.unsupportedFunction1.empty())
    {
        // A time-varying atmBoundaryLayer entry (a wind rose, a ramped Uref). Reading past it would leave
        // brae on the DEFAULT for that parameter -- a silently different inlet profile, not a failure.
        throw std::runtime_error(
            "brae: patch " + p.name + " has " + d.type + " with a non-constant Function1 entry ('"
            + d.unsupportedFunction1 + "'). brae evaluates only `constant`/`uniform` Function1 entries, "
            "so the prescribed variation would be lost. Replace it with a constant.");
    }
