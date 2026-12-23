// makePatchFieldImpl (fv_patch_field.cuh), family multiphase:
//     permeableAlphaPressureInletOutletVelocity
// A fragment of the factory's body, included there once at its place in the chain of branches; the chain
// is first-match, so its order is the factory's. It uses the function's parameters and the locals
// declared before it, and is not a header of its own.

    if (d.type == "permeableAlphaPressureInletOutletVelocity")
    {
        if constexpr (std::is_same_v<T, vector>)
        {
            if (!d.hasValue)
                throw std::runtime_error("brae: permeableAlphaPressureInletOutletVelocity on patch " + p.name +
                    " has no `value`, which OpenFOAM reads MUST_READ.");
            if (d.phiName != "phi")
                throw std::runtime_error("brae: permeableAlphaPressureInletOutletVelocity on patch " + p.name +
                    " names `phi " + d.phiName + "`. With a MASS flux its refValue is phi/(rho*magSf) "
                    "(the .C's dimMass/dimTime branch); brae carries the volumetric form only.");
            std::vector<vector> readValue = d.valueUniform
                ? std::vector<vector>(static_cast<std::size_t>(p.size), d.uniformValue) : d.values;
            return std::make_unique<PermeableAlphaPressureInletOutletVelocityPatchField>(
                p, d.vhAlphaName.empty() ? std::string("none") : d.vhAlphaName,
                d.hasAlphaMin ? d.alphaMin : scalar(1), std::move(readValue));
        }
        else
        {
            throw std::runtime_error("brae: permeableAlphaPressureInletOutletVelocity on patch " + p.name +
                                     " is a VELOCITY condition and the field is not a vector.");
        }
    }
