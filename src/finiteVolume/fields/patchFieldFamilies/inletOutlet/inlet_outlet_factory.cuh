// makePatchFieldImpl (fv_patch_field.cuh), family inletOutlet:
//     advective, acousticWaveTransmissive, inletOutlet, outletInlet
// A fragment of the factory's body, included there once at its place in the chain of branches; the chain
// is first-match, so its order is the factory's. It uses the function's parameters and the locals
// declared before it, and is not a header of its own.

    // advective: the dictionary constructor (advectiveFvPatchField.C:77-115) reads lInf if present, then REQUIRES fieldInf and
    // stops on a negative lInf
    if (d.type == "advective")
    {
        if constexpr (!std::is_same_v<T, vector>)
        {
            throw std::runtime_error(
                "brae: patch '" + p.name + "' is `advective` on a field that is not a velocity. brae ports "
                "advectiveFvPatchField for U under gpuPimpleFoam only; refusing rather than running it as a mixed "
                "condition whose valueFraction nothing updates.");
        }
        else
        {
            const bool hasLInf = d.advLInf > -1e299;
            if (hasLInf && !d.hasAdvFieldInf)
            {
                throw std::runtime_error(
                    "brae: advective patch '" + p.name + "' has `lInf` and no `fieldInf`. OpenFOAM requires fieldInf "
                    "whenever lInf is given (advectiveFvPatchField.C:101-103, readEntry).");
            }
            if (hasLInf && d.advLInf < 0)
            {
                throw std::runtime_error(
                    "brae: advective patch '" + p.name + "' has lInf < 0, which OpenFOAM stops on (\"unphysical lInf "
                    "specified (lInf < 0)\", advectiveFvPatchField.C:106-114).");
            }
            return std::make_unique<AdvectivePatchField<T>>(p, readValueOf(), hasLInf ? d.advLInf : scalar(-1.0e+15),
                                                            d.advFieldInfT);
        }
    }
    // acousticWaveTransmissive: advective's dictionary constructor (acousticWaveTransmissiveFvPatchField.C:66-74 calls it,
    // so lInf, fieldInf and the value are read as advective reads them), then its REQUIRED advectiveSpeed (:73). Built where
    // advective is, on a velocity, and maintained by the same per-step update with the constant speed
    if (d.type == "acousticWaveTransmissive")
    {
        if constexpr (!std::is_same_v<T, vector>)
        {
            throw std::runtime_error(
                "brae: patch '" + p.name + "' is `acousticWaveTransmissive` on a field that is not a velocity. brae ports "
                "acousticWaveTransmissiveFvPatchField for U (gpuPimpleFoam, interFoam) and for p under rhoCentralFoam only; "
                "refusing rather than running it as a mixed condition whose valueFraction nothing updates.");
        }
        else
        {
            const bool hasLInf = d.advLInf > -1e299;
            if (!d.hasAdvSpeed)
            {
                throw std::runtime_error(
                    "brae: acousticWaveTransmissive patch '" + p.name + "' has no `advectiveSpeed`, which OpenFOAM "
                    "requires (acousticWaveTransmissiveFvPatchField.C:73, dict.get).");
            }
            if (hasLInf && !d.hasAdvFieldInf)
            {
                throw std::runtime_error(
                    "brae: acousticWaveTransmissive patch '" + p.name + "' has `lInf` and no `fieldInf`. OpenFOAM requires "
                    "fieldInf whenever lInf is given (advectiveFvPatchField.C:101-103, readEntry).");
            }
            if (hasLInf && d.advLInf < 0)
            {
                throw std::runtime_error(
                    "brae: acousticWaveTransmissive patch '" + p.name + "' has lInf < 0, which OpenFOAM stops on "
                    "(\"unphysical lInf specified (lInf < 0)\", advectiveFvPatchField.C:105-113).");
            }
            return std::make_unique<AdvectivePatchField<T>>(p, readValueOf(), hasLInf ? d.advLInf : scalar(-1.0e+15),
                                                            d.advFieldInfT, /*constantSpeed=*/true, d.advSpeed);
        }
    }
    if (d.type == "inletOutlet")   // refValue = inletValue (fall back to value if inletValue omitted)
    {
        requireInletKey("inletValue");
        const auto v = inletOrValue(d);
        return std::make_unique<InletOutletPatchField<T>>(p, v.uniform, v.uniformValue, v.values,
                                                          readValueOf(), /*extrapolateIfAbsent=*/true);
    }
    // outletInlet: the same mixed BC with the flux test inverted -- outflow (phi >= 0) takes the
    // prescribed outletValue, inflow extrapolates. The class and its device category existed already;
    // nothing constructed it, so a case naming it was refused. (pimpleFoam/LES/NACA4412 uses it.)
    if (d.type == "outletInlet")
    {
        requireInletKey("outletValue");
        const auto v = inletOrValue(d);   // outletValue is read into the same slot
        return std::make_unique<OutletInletPatchField<T>>(p, v.uniform, v.uniformValue, v.values,
                                                          readValueOf(), /*extrapolateIfAbsent=*/true);
    }
