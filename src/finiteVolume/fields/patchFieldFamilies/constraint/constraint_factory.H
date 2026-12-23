// makePatchFieldImpl (fv_patch_field.cuh), family constraint:
//     the cyclics, the coupled interfaces, empty, symmetry, wedge
// A fragment of the factory's body, included there once at its place in the chain of branches; the chain
// is first-match, so its order is the factory's. It uses the function's parameters and the locals
// declared before it, and is not a header of its own.

    // cyclic: the device-resident solver couples it via appended internal faces (DeviceMesh), so the host patch
    // field is a no-op placeholder here (its value is unused; the FvPatch type "cyclic" drives the device skip).
    // ...EXCEPT in the OF-mirror tree, where the driver has attached the coupling to the mesh patch and
    // the host operators branch on it: there a cyclic is a real coupled patch field.
    // cyclicSlip and nonuniformTransformCyclic: cyclicFvPatchField with only a new TypeName (isCyclicAliasType)
    // the aliases spelled out, not isCyclicAliasType(d.type): tests/brae_patch_types_vs_factory.py reads the factory's
    // branches by their literal type names and holds patchFieldTypeNames to them
    if ((d.type == "cyclic" || d.type == "cyclicSlip" || d.type == "nonuniformTransformCyclic") && p.coupled)
    {
        return std::make_unique<CoupledCyclicPatchField<T>>(p);
    }
    // a coincident cyclicACMI pair the interFoam host loop coupled (cyclic_acmi_cpp): its AMI maps every
    // face onto its twin with weight 1, so cyclicACMIFvPatchField's value and coefficients are the
    // cyclic's, on the areas the mask scaled
    if (d.type == "cyclicACMI" && p.coupled)     return std::make_unique<CoupledCyclicPatchField<T>>(p);
    // a cyclicAMI pair the interFoam host loop coupled (cyclic_ami_cpp): coupledFvPatchField's value and
    // snGrad, with patchNeighbourField the AMI interpolate the patch's stencil carries.
    // cyclicPeriodicAMI is the entry geometric_field.cuh synthesises for a periodic AMI patch the field file
    // leaves out: OpenFOAM's setConstraintTypes takes such a patch through its cyclicAMI group, a
    // cyclicAMIFvPatchField (cyclicAMIFvPatch.C:41-48 gives the mesh patch a cyclicAMIFvPatch)
    if ((d.type == "cyclicAMI" || d.type == "cyclicPeriodicAMI") && p.coupled)
    {
        return std::make_unique<CoupledCyclicPatchField<T>>(p);
    }
    if (isCoupledInterfaceType(d.type))          return std::make_unique<ZeroGradientPatchField<T>>(p);
    if (d.type == "empty")           return std::make_unique<EmptyPatchField<T>>(p);
    if (d.type == "symmetryPlane" || d.type == "symmetry" || d.type == "slip")
        // slip = OF basicSymmetry, with assignable() false where symmetry's is true -- see the class
        return std::make_unique<SymmetryPlanePatchField<T>>(p, /*slip=*/d.type == "slip");
    if (d.type == "wedge")   // axisymmetric constraint: the geometry IS the boundary condition
    {
        const WedgeGeometry w = wedgeGeometry(p);
        return std::make_unique<WedgePatchField<T>>(p, w.faceT, w.cellT);
    }
