// fv_patch_field.cuh, family velocityInlets:
//     makeScaledProfileVelocity
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// ScaledProfileVelocityPatchField from a patch's data: the read value (OpenFOAM evaluates from the cells at construction
// without one -- flowRateOutletVelocityFvPatchVectorField.C:88-91, matchedFlowRateOutletVelocity...C:73-76,
// flowRateInletVelocity...C:94-97 -- which brae does not) and a constant rate (the outlet's and the extrapolated inlet's
// Function1 of time is evaluated at every updateCoeffs; brae holds a constant only)
inline std::unique_ptr<fvPatchField<vector>> makeScaledProfileVelocity(
    const FvPatch& p,
    const PatchFieldData<vector>& d,
    ScaledProfileKind kind,
    bool mass,
    scalar rhoFallback,
    scalar rateOverDensity = 1,
    const std::string& densityField = "rho")
{
    const std::string who = "brae: " + d.type + (kind == ScaledProfileKind::InletExtrapolated
                                                 ? std::string(" with extrapolateProfile") : std::string())
                          + " on patch " + p.name;
    if (!d.hasValue)
    {
        throw std::runtime_error(who + " gives no `value`; OpenFOAM then evaluates it from the cells at construction, "
                                 "which brae does not. Give the patch a value.");
    }
    std::vector<vector> readValue = d.valueUniform
                                  ? std::vector<vector>(static_cast<std::size_t>(p.size), d.uniformValue)
                                  : d.values;
    if (readValue.size() != static_cast<std::size_t>(p.size))
    {
        throw std::runtime_error(who + ": its value has " + std::to_string(readValue.size()) + " entries for "
                                 + std::to_string(p.size) + " faces.");
    }
    scalar rate = 0;
    if (kind != ScaledProfileKind::MatchedOutlet)
    {
        const Function1& f = d.flowRateFunction1.empty() ? Function1::constant(d.flowRate) : d.flowRateFunction1;
        if (!f.isConstant())
        {
            throw std::runtime_error(who + " gives its rate as a " + std::string(f.typeName()) + "; brae takes a "
                                     "constant rate here, where OpenFOAM evaluates the Function1 at every update.");
        }
        // a mass rate over a constant density (flowRateDensity): the volumetric update at the rate F/c
        rate = f.value(0) / rateOverDensity;
    }
    if (p.nf.size() != static_cast<std::size_t>(p.size) || p.magSf.size() != static_cast<std::size_t>(p.size))
    {
        throw std::runtime_error(who + ": the patch carries no face normals or areas.");
    }
    auto sp = std::make_unique<ScaledProfileVelocityPatchField>(p, kind, rate, mass, rhoFallback, d.inletPatchName,
                                                                std::move(readValue));
    sp->setDensityField(densityField);
    return sp;
}

