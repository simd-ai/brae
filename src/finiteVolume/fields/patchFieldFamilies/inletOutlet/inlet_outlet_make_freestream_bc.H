// fv_patch_field.cuh, family inletOutlet:
//     freestream with a freestreamBC sub-condition (makeFreestreamBC)
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// freestream with a `freestreamBC` sub-dictionary and no freestreamValue (freestreamFvPatchField.C:73-82). OpenFOAM requires
// the patch's own `value` here (:81, readValueEntry MUST_READ) and builds the sub-condition with fvPatchField::New, any type
// its dictionary names. brae builds it with this factory and takes its evaluated values as the refValue, for the
// sub-conditions whose evaluate it forms here:
//  * fixedValue: evaluate() leaves its value as read (fixedValueFvPatchField.H: no updateCoeffs of its own);
//  * timeVaryingMappedFixedValue: MappedFile::value at the update's time (timeVaryingMappedFixedValueFvPatchField.C:
//    171-190), its boundaryData mapped once and held where it has one time (MappedFile.C:685-690), or a table the driver
//    interpolates at every update (freestreamBCTableFields).
// Any other sub-condition is refused by name: evaluating it needs the driver to run its updateCoeffs inside freestream's.
// CONTROL BRAE_CONTROL_FREESTREAM_BC_OUTER_VALUE=1: the refValue is the patch's own `value`, the sub-condition read and
// not evaluated (the fail-proof of tests/bc_rows/rows_vfuv.py's freestream-freestreamBC rows)
template <typename T>
std::unique_ptr<fvPatchField<T>> makePatchField(const FvPatch& p, const PatchFieldData<T>& d);

template <typename T>
std::unique_ptr<fvPatchField<T>> makeFreestreamBC(
    const FvPatch& p,
    const PatchFieldData<T>& d)
{
    const std::string who = "brae: patch '" + p.name + "' is `freestream` with its free-stream value from a `freestreamBC` "
                            "sub-dictionary";
    if (!d.freestreamBC)
    {
        throw std::runtime_error(who + ", which brae cannot read (" + d.freestreamBCError + "); OpenFOAM builds the "
                                 "condition from it (freestreamFvPatchField.C:76-77).");
    }
    const PatchFieldData<T>& sd = *d.freestreamBC;
    if (!d.hasValue)
    {
        throw std::runtime_error(who + " and no `value`, which OpenFOAM then requires (freestreamFvPatchField.C:79-81, "
                                 "MUST_READ).");
    }
    std::vector<T> readValue;
    if (d.valueUniform)
    {
        readValue.assign(static_cast<std::size_t>(p.size), d.uniformValue);
    }
    else
    {
        readValue = d.values;
    }
    if (readValue.size() != static_cast<std::size_t>(p.size))
    {
        throw std::runtime_error(who + ": its `value` holds " + std::to_string(readValue.size()) + " values for "
                                 + std::to_string(p.size) + " faces.");
    }
    if (sd.type != "fixedValue" && sd.type != "timeVaryingMappedFixedValue")
    {
        throw std::runtime_error(who + " naming `" + sd.type + "`. brae evaluates a fixedValue or a "
                                 "timeVaryingMappedFixedValue there; OpenFOAM runs any condition's updateCoeffs inside "
                                 "freestream's (freestreamFvPatchField.C:178-182), which brae does not for this one.");
    }
    std::shared_ptr<fvPatchField<T>> sub(makePatchField<T>(p, sd).release());
    // freestream's updateCoeffs evaluates the sub-condition before it takes its values (:178-181): a fixedValue's are
    // its entry's, a timeVaryingMappedFixedValue's the mapping (its dictionary `value` stands only until then). The
    // factory constructs neither evaluated, so its value() is still zero here: taken unevaluated, the refValue was 0 on
    // every face (Arrhenius 6838874, the U arms refused for a patch velocity of zero, k and T far from OpenFOAM)
    sub->evaluate(std::vector<T>());
    std::vector<T> refValue;
    if (const auto* tv = dynamic_cast<const TimeVaryingMappedPatchField<T>*>(sub.get()))
    {
        if (tv->hasTimeTable())
        {
            const std::size_t slash = d.sourcePath.rfind('/');
            const std::string field = slash == std::string::npos ? d.sourcePath : d.sourcePath.substr(slash + 1);
            bool claimed = false;
            for (const std::string& f : freestreamBCTableFields())
            {
                claimed = claimed || f == field;
            }
            if (!claimed)
            {
                throw std::runtime_error(who + " naming a timeVaryingMappedFixedValue with a boundaryData time table, "
                                         "which OpenFOAM interpolates in the run's time at every update "
                                         "(freestreamFvPatchField.C:178-182, MappedFile.C:655-757). This driver does "
                                         "not re-evaluate it on " + field + "; refusing rather than hold its value at "
                                         "the start.");
            }
        }
        // the start's mapped values (the table's at the start time): what the first update's evaluate gives where the
        // driver does not re-evaluate it, and its seed where it does
        refValue = tv->mappedValues();
    }
    else
    {
        refValue = sub->value();
    }
    if (refValue.size() != static_cast<std::size_t>(p.size))
    {
        throw std::runtime_error(who + ": its `" + sd.type + "` gives " + std::to_string(refValue.size())
                                 + " values for " + std::to_string(p.size) + " faces.");
    }
    static const bool outerValue = std::getenv("BRAE_CONTROL_FREESTREAM_BC_OUTER_VALUE") != nullptr;
    if (outerValue)
    {
        static bool said = false;
        if (!said)
        {
            std::printf("  *** CONTROL MODE: freestream's freestreamBC is not evaluated, the patch's value stands as the "
                        "free stream. This run is deliberately wrong. ***\n");
            said = true;
        }
        refValue = readValue;
    }
    return std::make_unique<FreestreamBCPatchField<T>>(p, std::move(sub), std::move(refValue), std::move(readValue),
                                                      !outerValue);
}

