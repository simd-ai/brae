// makePatchFieldImpl (fv_patch_field.cuh), family pressureVelocity:
//     pressureInletOutletVelocity with a tangentialVelocity
// A fragment of the factory's body, included there once at its place in the chain of branches; the chain
// is first-match, so its order is the factory's. It uses the function's parameters and the locals
// declared before it, and is not a header of its own.

    if (d.type == "pressureInletOutletVelocity" && d.hasTangentialVelocity)
    {
        // OF: refValue = tangentialVelocity - n*(n & tangentialVelocity), i.e. the tangential component
        // is DRIVEN, not free (pressureInletOutletVelocityFvPatchVectorField.C:86-92, :130-136, formed once at
        // construction). interFoam claims the entry before the factory runs (inter_case_cpp.cu,
        // claimTangentialVelocity) and hands it to the built patch field. A driver whose update forms the
        // directionMixed value from the refValue (carriesRotatingPiov: simpleFoam's, pimpleFoam's and rhoSimpleFoam's
        // DeviceSimpleSolver, rhoCentralFoam's createFields) is handed it here, as rotatingPressureInletOutletVelocity's
        // refValue is below; every other caller keeps the refusal.
        if constexpr (std::is_same<T, vector>::value)
        {
            if (genericUpdateCarried() & carriesRotatingPiov)
            {
                const std::string who = "brae: patch " + p.name + " is pressureInletOutletVelocity with a "
                                        "`tangentialVelocity` ";
                auto piov = std::make_unique<PressureInletOutletVelocityPatchField<T>>(
                    p,
                    d.valueUniform,
                    d.uniformValue,
                    d.values);
                // Field::assign reads nothing for a patch with no faces (Field.C:216, `if (len)`), so neither the
                // entry's form nor its length can stop OpenFOAM there; the refValue it makes is empty
                if (p.size == 0)
                {
                    return piov;
                }
                if (d.tvUnparsed)
                {
                    throw std::runtime_error(who + "written before its `type`; brae's reader parses the entry only once "
                                             "it knows the patch is pressureInletOutletVelocity. Write `type` first.");
                }
                if (d.tvBare)
                {
                    throw std::runtime_error(who + "without `uniform` or `nonuniform`; OpenFOAM reads it as a "
                                             "vectorField and stops there (Field.C:254-259).");
                }
                std::vector<vector> tv;
                if (d.tvUniform)
                {
                    tv.assign(static_cast<std::size_t>(p.size), d.tvUniformValue);
                }
                else
                {
                    tv = d.tvValues;
                }
                // CONTROL BRAE_CONTROL_PIOV_TANGENTIAL_DROPPED=1: the entry read and dropped, a plain
                // pressureInletOutletVelocity with refValue zero -- the bc_rows tangential arm's wrong form
                static const bool dropped = std::getenv("BRAE_CONTROL_PIOV_TANGENTIAL_DROPPED") != nullptr;
                if (!dropped)
                {
                    // vectorField(name, dict, p.size()): a list of another length is a FatalIOError (Field.C), and
                    // setTangentialVelocity refuses it by name
                    piov->setTangentialVelocity(std::move(tv));
                }
                return piov;
            }
        }
        throw std::runtime_error(
            "brae: patch " + p.name + " is pressureInletOutletVelocity with a `tangentialVelocity` entry, "
            "which this solver does not apply -- it would silently run with zero tangential velocity. Only "
            "interFoam's host loop carries it.");
    }
