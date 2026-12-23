// makePatchFieldImpl (fv_patch_field.cuh), family genericUpdate:
//     fixedMean, copiedFixedValue
// A fragment of the factory's body, included there once at its place in the chain of branches; the chain
// is first-match, so its order is the factory's. It uses the function's parameters and the locals
// declared before it, and is not a header of its own.

    // fixedMean: a fixedValue whose face values are the adjacent cell values, shifted or scaled so their
    // area-weighted mean equals `meanValue` (OF fixedMeanFvPatchField). Seeded from `value`; ONLY
    // gpuPimpleFoam recomputes it per step (collectFixedMean / collectFanPressure, and setupCodedBCs on
    // gpuSimpleFoam too for the coded pair). Every driver without those hooks must refuse at its READ
    // sites via frozen_bc_guard.cuh -- this factory cannot, because it does not know its caller, and
    // the earlier version of this comment claimed "the solver" did it unconditionally: the
    // unhonoured-contract pattern this tree keeps finding, with the freeze silent.
    if (d.type == "fixedMean" || d.type == "fixedMeanOutletInlet")
    {
        // meanValue is a Function1<Type> both constructors require (fixedMeanFvPatchField.C:54,
        // fixedMeanOutletInletFvPatchField.C:55); brae holds its constant form. Any other is carried as unheld and refused
        // by name, with the field, where a driver would make the update (DeviceSimpleSolver::setGenericUpdates,
        // collectFixedMean) or by the guard of a driver that does not (frozen_bc_guard.cuh)
        const std::string meanUnheld = !d.meanValueForm.empty() ? d.meanValueForm
                                     : !d.hasMeanValue          ? std::string("missing")
                                                                : std::string();
        // `value` is MUST_READ in both (fixedValueFvPatchField's dictionary constructor;
        // fixedMeanOutletInletFvPatchField.C:59)
        if (!d.hasValue)
        {
            throw std::runtime_error("brae: " + d.type + " on patch " + p.name + " has no `value`, which OpenFOAM "
                                     "requires.");
        }
        if (d.type == "fixedMean")
        {
            return std::make_unique<FixedMeanPatchField<T>>(
                p,
                d.valueUniform,
                d.uniformValue,
                d.values,
                d.meanValue,
                meanUnheld);
        }
        if (!(genericUpdateCarried() & carriesFixedMeanOutletInlet))
        {
            throw std::runtime_error(
                "brae: patch " + p.name + " is fixedMeanOutletInlet, whose refValue OpenFOAM holds to the cells' "
                "area-weighted mean at every updateCoeffs (fixedMeanOutletInletFvPatchField.C:107-136); this solver "
                "does not make that update on this field. Refusing rather than hold the patch at its file value.");
        }
        return std::make_unique<FixedMeanOutletInletPatchField<T>>(
            p,
            d.valueUniform,
            d.uniformValue,
            d.values,
            d.meanValue,
            meanUnheld);
    }
    if (d.type == "copiedFixedValue")
    {
        if constexpr (std::is_same_v<T, scalar>)
        {
            if (!(genericUpdateCarried() & carriesCopiedFixedValue))
            {
                throw std::runtime_error(
                    "brae: patch " + p.name + " is copiedFixedValue, which copies " +
                    (d.sourceFieldName.empty() ? std::string("another field's") : "`" + d.sourceFieldName + "`'s")
                    + " patch values at every updateCoeffs (copiedFixedValueFvPatchScalarField.C:95-108); this "
                    "solver does not make that copy on this field. Refusing rather than hold the patch at its file "
                    "value.");
            }
            if (d.sourceFieldName.empty())
            {
                throw std::runtime_error("brae: copiedFixedValue on patch " + p.name + " has no `sourceFieldName`, "
                                         "which OpenFOAM requires (copiedFixedValueFvPatchScalarField.C:54).");
            }
            if (!d.hasValue)
            {
                throw std::runtime_error("brae: copiedFixedValue on patch " + p.name + " has no `value`, which "
                                         "OpenFOAM requires.");
            }
            return std::make_unique<CopiedFixedValuePatchField>(p, d.valueUniform, d.uniformValue, d.values,
                                                                d.sourceFieldName);
        }
        else
        {
            throw std::runtime_error("brae: patch " + p.name + " is copiedFixedValue on a field that is not a scalar; "
                                     "OpenFOAM declares it for scalar fields only "
                                     "(copiedFixedValueFvPatchScalarField.C:121-128).");
        }
    }
