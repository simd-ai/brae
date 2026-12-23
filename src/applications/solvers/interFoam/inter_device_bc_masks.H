// inter_device_bc_masks.H -- the device step's per-face boundary masks
//
// PART OF runInterFoamDevice (inter_driver_device.cu), INCLUDED IN PLACE inside it; not a standalone header.
// The per-boundary-face masks the device step reads: alpha's fixesValue and its empty/wedge flags (MULES,
// MULESTemplates.C), constrainHbyA's assignable test (constrainHbyA.C), U's fixesValue and the patches that name
// rhoPhi; the flux U's inletOutlet switches read at the two driver-level sites; alpha's per-face fixes control.
// Built before the time loop, rebuilt after a topology change.
//
// These lines were cut verbatim from inter_driver_device.cu by tools/split/split_interfoam_bc.py. They compile in the
// enclosing function's scope, read and write its locals, and the names they declare stay in scope after the
// #include. A change here is a change to that function; tools/split/check_tu_identity.py compares the
// translation unit with an unsplit one.
//
// ---- inter_driver_device.cu, verbatim ----
    // the masks the device needs that the mesh does not carry. IN A LAMBDA because a topology change
    // re-runs it: they are per boundary FACE, and hexRef8 splits boundary faces within their patch.
    std::vector<int> aFixes, aFlag, takeU, uFixes, uNamesRhoPhi;
    const auto buildBoundaryMasks = [&]()
    {
        aFixes.clear(); aFlag.clear(); takeU.clear(); uFixes.clear(); uNamesRhoPhi.clear();
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            // EVERY DEVICE BOUNDARY ARRAY IS [non-coupled patches, in patch order] (device_mesh.cuh:41-44).
            // A loop over all of fvp here makes the mask longer than the device's boundary-face count and
            // shifts every patch after the pair onto the wrong faces.
            if (isCoupledInterfaceType(fvp[pi].type)) continue;
            const int fx = f.alpha1.boundary[pi]->fixesValue() ? 1 : 0;
            const int fl = (fvp[pi].type == "empty") ? 1 : ((fvp[pi].type == "wedge") ? 2 : 0);
            for (label i = 0; i < fvp[pi].size; ++i)
            {
                aFixes.push_back(fx);
                aFlag.push_back(fl);
                // constrainHbyA.C:56-67: U's value where U is not assignable, but HbyA's own on a
                // fixedFluxExtrapolatedPressure p_rgh patch
                takeU.push_back(constrainHbyATakesU(*f.U.boundary[pi], *f.p_rgh.boundary[pi]) ? 1 : 0);
                uFixes.push_back(f.U.boundary[pi]->fixesValue() ? 1 : 0);
                uNamesRhoPhi.push_back(f.U.boundary[pi]->fluxName() == "rhoPhi" ? 1 : 0);
            }
        }
    };
    buildBoundaryMasks();
    DeviceBuffer<int> dAFixes(aFixes), dAFlag(aFlag), dTakeU(takeU), dUFixes(uFixes), dUNamesRhoPhi(uNamesRhoPhi);
    // ...and whether any U patch names rhoPhi at all, which is what selects the named switch flux
    const bool uNamesRhoPhiAny =
        std::find(uNamesRhoPhi.begin(), uNamesRhoPhi.end(), 1) != uNamesRhoPhi.end();
    // the flux U's switches read at the two driver-level sites, from the HOST fields: the named one per
    // patch, as the step builds it on the device (DeviceInterStepControls::uFluxIsRhoPhi). phi's own
    // device array is passed through untouched when no patch names rhoPhi.
    const auto uSwitchFlux = [&](const DeviceBuffer<scalar>& phiB) -> DeviceBuffer<scalar>
    {
        std::vector<scalar> v;
        if (!uNamesRhoPhiAny || f.rhoPhi.boundary.size() != fvp.size())
        {
            phiB.copyTo(v);
            return DeviceBuffer<scalar>(v);
        }
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type)) continue;
            const std::vector<scalar>& src = (f.U.boundary[pi]->fluxName() == "rhoPhi")
                                           ? f.rhoPhi.boundary[pi] : f.phi.boundary[pi];
            v.insert(v.end(), src.begin(), src.end());
        }
        return DeviceBuffer<scalar>(v);
    };
    // ...and one of them is NOT a property of the patch but of the face and the instant. alpha's
    // variableHeightFlowRate is a MIXED condition whose rebuild() sets valueFraction to 1 on an INFLOW
    // face and 0 on the rest (fv_patch_field.cuh: `if (!(phi < -SMALL)) continue`), so a mask taken once
    // from fixesValue() answers per patch a question OpenFOAM asks per face per update, and MULES limits
    // with it. Refreshed wherever alpha's boundary is re-evaluated, from the patch's OWN valueFraction,
    // and left alone for every other condition.
    // ...BUT THAT IS NOT THE QUESTION MULES ASKS. MULESTemplates.C:337 tests `psiPf.fixesValue()`, a property of
    // the PATCH, and mixedFvPatchField::fixesValue() is `return true` (mixedFvPatchField.H:197) whatever the
    // valueFraction -- so every face of a variableHeightFlowRate patch joins the extrema, the outflow ones
    // included, as the host's mules_cpp.cu has them. The per-face mask dropped the outflow faces. MEASURED on
    // RAS/electrostaticDeposition, two steps, device against OpenFOAM: U 1.7e-05 with the per-face mask, where
    // OpenFOAM against itself at one more digit of tolerance moves 2.8e-06 and the host arm reads 1.8e-07.
    // BRAE_CONTROL_DEVICE_ALPHA_FIXES_PER_FACE=1 puts the per-face mask back -- the gate's control.
    bool hasPerFaceAlphaFixes = false;
    if (std::getenv("BRAE_CONTROL_DEVICE_ALPHA_FIXES_PER_FACE") != nullptr)
    {
        std::printf("  *** CONTROL MODE: alpha's fixesValue mask on a variableHeightFlowRate patch is taken per face. "
                    "This run is deliberately wrong. ***\n");
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (f.alpha1.boundary[pi]->isVariableHeightFlowRate()) hasPerFaceAlphaFixes = true;
        }
    }
    auto refreshAlphaFixes = [&]()
    {
        if (!hasPerFaceAlphaFixes) return;
        std::vector<int> fx;
        fx.reserve(aFixes.size());
        for (std::size_t pi = 0; pi < fvp.size(); ++pi)
        {
            if (isCoupledInterfaceType(fvp[pi].type)) continue;
            const std::vector<scalar>* vf = f.alpha1.boundary[pi]->isVariableHeightFlowRate()
                                          ? f.alpha1.boundary[pi]->valueFractionPtr() : nullptr;
            const int patchFx = f.alpha1.boundary[pi]->fixesValue() ? 1 : 0;
            for (label i = 0; i < fvp[pi].size; ++i)
            {
                fx.push_back(vf && static_cast<std::size_t>(i) < vf->size()
                             ? ((*vf)[static_cast<std::size_t>(i)] > scalar(0.5) ? 1 : 0)
                             : patchFx);
            }
        }
        dAFixes.copyFrom(fx);
    };
