// makePatchFieldImpl (fv_patch_field.cuh), family multiphase:
//     freeSurfacePressure and freeSurfaceVelocity, refused
// A fragment of the factory's body, included there once at its place in the chain of branches; the chain
// is first-match, so its order is the factory's. It uses the function's parameters and the locals
// declared before it, and is not a header of its own.

    // codedFixedValue is handled above (seeded as fixedValue; the NVRTC device kernel overwrites its refValue per step).
    // freeSurfacePressure (pa + interfaceTrackingFvMesh::freeSurfacePressureJump) and freeSurfaceVelocity (its gradient
    // freeSurfaceSnGradU): each only forwards to the interface-tracking mesh, and on any other mesh OpenFOAM's error branch is
    // an empty comment (freeSurfacePressureFvPatchScalarField.C:156, freeSurfaceVelocityFvPatchVectorField.C:107), so it runs
    // as a plain fixedValue or a zero gradient with nothing said. Refused by name on every mesh: brae has no interface tracking
    if (d.type == "freeSurfacePressure" || d.type == "freeSurfaceVelocity")
    {
        throw std::runtime_error(
            "brae: patch " + p.name + " uses " + d.type + ", OpenFOAM's interface-tracking free-surface condition: its "
            "value comes from interfaceTrackingFvMesh (the free surface moved with the mesh on the finite-area method), which "
            "brae does not implement. On another mesh OpenFOAM runs it as a plain "
            + std::string(d.type == "freeSurfacePressure" ? "fixedValue" : "zero gradient")
            + " without saying so; brae refuses it instead.");
    }
