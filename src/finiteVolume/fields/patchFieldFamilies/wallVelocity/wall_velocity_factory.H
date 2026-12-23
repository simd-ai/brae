// makePatchFieldImpl (fv_patch_field.cuh), family wallVelocity:
//     the wall velocities, fixedNormalInletOutletVelocity
// A fragment of the factory's body, included there once at its place in the chain of branches; the chain
// is first-match, so its order is the factory's. It uses the function's parameters and the locals
// declared before it, and is not a header of its own.

    // movingWallVelocity -- OF movingWallVelocityFvPatchVectorField. It IS a fixedValue: updateCoeffs()
    // does `vectorField::operator=(Uwall())` and then defers to fixedValueFvPatchVectorField, and on a
    // STATIC mesh (`if (mesh.moving())` is false) it never assigns at all and is exactly the `value`
    // entry. So the patch field is a plain fixedValue here; the solver overwrites its refValue each
    // step from movingWallVelocity() when the mesh moves, which is the same split OF uses.
    //
    // A case that declares it WITHOUT a moving mesh therefore behaves correctly by construction: no
    // move, no overwrite, the value entry stands -- which is what OF does.
    if (d.type == "movingWallVelocity")
    {
        const auto v = inletOrValue(d);
        return std::make_unique<FixedValuePatchField<T>>(p, v.uniform, v.uniformValue, v.values);
    }
    if (d.type == "rotatingWallVelocity")
    {
        if constexpr (std::is_same<T, vector>::value)
        {
            if (!d.hasRwOmega || mag(d.rwAxis) <= scalar(0))
            {
                throw std::runtime_error(
                    "brae: rotatingWallVelocity on patch " + p.name + " needs `origin`, a non-zero `axis` and "
                    "`omega` (rotatingWallVelocityFvPatchVectorField.C:52-54).");
            }
            // A WRITTEN `value` IS HONOURED, as OpenFOAM honours it: readValueEntry succeeds, updateCoeffs is
            // NOT called, and the file's value stands until the first updateCoeffs of the run
            // (rotatingWallVelocityFvPatchVectorField.C:62-68). brae's evaluate() is that updateCoeffs, so the
            // value is seeded here and replaced there. It used to be refused, which stopped
            // RAS/mixerVesselAMI on both arms -- its `shaft` patch writes one.
            if (d.hasValue)
            {
                return std::make_unique<RotatingWallVelocityPatchField>(
                    p, d.rwOrigin, d.rwAxis, d.rwOmega, d.valueUniform, d.uniformValue, d.values);
            }
            return std::make_unique<RotatingWallVelocityPatchField>(p, d.rwOrigin, d.rwAxis, d.rwOmega);
        }
        else
        {
            throw std::runtime_error("brae: rotatingWallVelocity is a vector condition (patch " + p.name + ").");
        }
    }
    // the wall velocities of unit U12 (half B): TranslatingWallVelocityPatchField and TransformSlipPatchField above
    if (d.type == "translatingWallVelocity")
    {
        if constexpr (std::is_same<T, vector>::value)
        {
            if (!d.twUForm.empty())
            {
                throw std::runtime_error(
                    "brae: translatingWallVelocity on patch " + p.name + " gives `U` as `" + d.twUForm + " ...`. It is "
                    "a Function1 of time (translatingWallVelocityFvPatchVectorField.C:56, :110-111) and brae reads its "
                    "`constant` form only; refusing rather than holding a varying wall velocity fixed.");
            }
            if (!d.hasTwU)
            {
                throw std::runtime_error(
                    "brae: translatingWallVelocity on patch " + p.name + " has no `U` entry, which OpenFOAM requires "
                    "(translatingWallVelocityFvPatchVectorField.C:56).");
            }
            return std::make_unique<TranslatingWallVelocityPatchField>(p, d.twU);
        }
        else
        {
            throw std::runtime_error("brae: translatingWallVelocity is a vector condition (patch " + p.name + ").");
        }
    }
    if (d.type == "fixedNormalInletOutletVelocity")
    {
        if constexpr (std::is_same<T, vector>::value)
        {
            const std::string who = "brae: fixedNormalInletOutletVelocity on patch " + p.name + ": ";
            // fixTangentialInflow is dict.lookup (mandatory), normalVelocity dict.subDict (mandatory) and value
            // MUST_READ (fixedNormalInletOutletVelocityFvPatchVectorField.C:68-75)
            if (!d.hasFniovTangential)
            {
                throw std::runtime_error(who + "no `fixTangentialInflow`, which OpenFOAM requires (.C:68).");
            }
            if (!d.hasFniovNormal)
            {
                throw std::runtime_error(who + "no `normalVelocity` dictionary, which OpenFOAM requires (.C:69-72).");
            }
            if (d.fniovNormalType != "fixedValue" || !d.fniovNormalOther.empty())
            {
                throw std::runtime_error(
                    who + "its `normalVelocity` is `" + d.fniovNormalType + "`"
                    + (d.fniovNormalOther.empty() ? std::string() : " with `" + d.fniovNormalOther + "`")
                    + "; brae runs it with a plain fixedValue normalVelocity only, whose value does not move "
                    "(normalVelocity_->evaluate() at every updateCoeffs, .C:162).");
            }
            if (!d.hasFniovNormalValue)
            {
                throw std::runtime_error(who + "its fixedValue `normalVelocity` has no `value`.");
            }
            if (!d.hasValue)
            {
                throw std::runtime_error(who + "no `value`, which OpenFOAM requires (readValueEntry MUST_READ, .C:74).");
            }
            const std::size_t n = static_cast<std::size_t>(p.size);
            std::vector<vector> normal(n);
            std::vector<vector> value(n);
            for (std::size_t i = 0; i < n; ++i)
            {
                normal[i] = d.fniovNormalUniform ? d.fniovNormalUniformValue : d.fniovNormalValues.at(i);
                value[i] = d.valueUniform ? d.uniformValue : d.values.at(i);
            }
            return std::make_unique<FixedNormalInletOutletVelocityPatchField>(
                p,
                d.fniovTangential,
                std::move(normal),
                std::move(value));
        }
        else
        {
            throw std::runtime_error(
                "brae: fixedNormalInletOutletVelocity is a vector condition (patch " + p.name + ").");
        }
    }
