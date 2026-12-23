// fv_patch_field.cuh, family mapped:
//     the mapped family
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// mapped (mappedFixedValueFvPatchField, TypeName "mapped"): a fixedValue whose updateCoeffs sets the value to mappedField()
// (mappedPatchFieldBase.C:615-805) -- on a nearestCell mappedPatch the field's value in the cell holding each face centre
// plus the patch's offset, then, with setAverage, scaled (or shifted) to `average` over the patch's area. The sampling is
// the mesh patch's (polyMesh/boundary), which gpuPimpleFoam reads and drives on U; refused elsewhere (frozen_bc_guard.cuh).
class MappedFixedValuePatchField : public FixedValuePatchField<vector>
{
public:
    MappedFixedValuePatchField(
        const FvPatch& p,
        bool uniform,
        vector uval,
        std::vector<vector> vals,
        bool setAverage,
        vector average)
        : FixedValuePatchField<vector>(p, uniform, uval, std::move(vals)),
          setAverage_(setAverage),
          average_(average)
    {
    }
    bool setAverage() const
    {
        return setAverage_;
    }
    const vector& average() const
    {
        return average_;
    }
    // `interpolationScheme` as the entry gives it, and whether it does. OpenFOAM reads it under sampleMode nearestCell
    // only (mappedPatchFieldBase.C:384-387, mandatory there), which the mesh patch decides for mapped: the solver's
    // sampler checks it where it knows the mode (mapped::interpolationSchemeOf, mapped_interpolation.cuh)
    void setInterpolationScheme(
        std::string scheme,
        bool given)
    {
        interpolationScheme_ = std::move(scheme);
        hasInterpolationScheme_ = given;
    }
    const std::string& interpolationScheme() const
    {
        return interpolationScheme_;
    }
    bool hasInterpolationScheme() const
    {
        return hasInterpolationScheme_;
    }

private:
    bool setAverage_ = false;
    vector average_{0, 0, 0};
    std::string interpolationScheme_;
    bool hasInterpolationScheme_ = false;
};

// The sampling a mappedPatchBase reads from a dictionary (mappedPatchBase.C:1322-1421), as the mesh reader keeps a
// mappedPatch's (PatchInfo, primitive_mesh.cuh): empty strings are keys the entry does not give, `other` the first key
// read that the samplers do not interpret (sampleWorld, coupleGroup, sampleDatabase, AMIMethod, ...), so a consumer
// refuses it by name. The three offset forms (.C:1382-1420): `offset` (uniform), `offsets` (nonuniform, one per face,
// read as the pointField it is) and `distance` (normal); which one applies is mapped::samplePoints's
struct MappedSampling
{
    std::string mode;
    std::string region;
    std::string patch;
    std::string offsetMode;
    vector      offset{0, 0, 0};
    bool        hasOffset = false;
    std::vector<vector> offsets;
    bool        hasOffsets = false;
    scalar      distance = 0;
    bool        hasDistance = false;
    std::string other;
    // the AMI's keys, which its constructor reads in every sampleMode and nearestPatchFaceAMI uses
    // (AMIInterpolation.C:562-564, advancingFrontAMI.C:496-523, faceAreaWeightAMI.C:599): requireMatch, and the first
    // of the others present, refused by name there (mapped::amiStencil)
    bool        requireMatch = true;
    std::string amiOther;
};

// A pointField entry as Field<vector>::assign reads it (Field.C:214-267): `uniform (x y z)` for every face, or
// `nonuniform List<vector> N(...)` of exactly the patch's size (a larger list is truncated only under
// allowConstructFromLargerSize, which mappedPatchBase does not set). Every other form is OpenFOAM's FatalIOError, refused
// here by name. `who` prefixes the refusal
inline std::vector<vector> readPointFieldEntry(
    const std::vector<std::string>& t,
    std::size_t n,
    const std::string& who,
    const std::string& key)
{
    if (t.empty() || (t.front() != "uniform" && t.front() != "nonuniform"))
    {
        throw std::runtime_error(who + "`" + key + "` must start with `uniform` or `nonuniform` (Field.C:214-267 stops "
                                 "on any other form).");
    }
    std::size_t k = 1;
    long declared = -1;
    if (t.front() == "nonuniform")
    {
        if (k < t.size() && t[k].rfind("List<", 0) == 0)
        {
            ++k;
        }
        if (k + 1 < t.size() && t[k] != "(" && t[k + 1] == "(")
        {
            declared = static_cast<long>(foamReadScalar(t[k]));
            ++k;
        }
    }
    std::vector<scalar> nums;
    for (; k < t.size(); ++k)
    {
        if (t[k] == "(" || t[k] == ")")
        {
            continue;
        }
        nums.push_back(static_cast<scalar>(foamReadScalar(t[k])));
    }
    if (nums.size() % 3 != 0 || (t.front() == "uniform" && nums.size() != 3))
    {
        throw std::runtime_error(who + "`" + key + "` does not read as vectors.");
    }
    std::vector<vector> out;
    for (std::size_t i = 0; i < nums.size(); i += 3)
    {
        out.push_back(vector{nums[i], nums[i + 1], nums[i + 2]});
    }
    if (t.front() == "uniform")
    {
        return std::vector<vector>(n, out.front());
    }
    if ((declared >= 0 && static_cast<std::size_t>(declared) != out.size()) || out.size() != n)
    {
        throw std::runtime_error(who + "`" + key + "`: Size " + std::to_string(out.size()) + " is not equal to the "
                                 "given value of " + std::to_string(n) + " (Field.C:253-262).");
    }
    return out;
}

// mappedField (mappedFieldFvPatchField, TypeName "mappedField"): mapped's update (mappedFieldFvPatchField.C:167-187,
// mappedPatchFieldBase::mappedField) with the sampling read from the condition's own dictionary
// (mappedFieldFvPatchField.C:47-58 constructs a mappedPatchBase from it) instead of the mesh patch's, so the mesh patch
// may be of any type. Run by the same sampler as mapped (DeviceSimpleSolver::mappedInletOf), on U.
class MappedFieldPatchField : public MappedFixedValuePatchField
{
public:
    MappedFieldPatchField(
        const FvPatch& p,
        bool uniform,
        vector uval,
        std::vector<vector> vals,
        bool setAverage,
        vector average,
        MappedSampling sampling)
        : MappedFixedValuePatchField(p, uniform, uval, std::move(vals), setAverage, average),
          sampling_(std::move(sampling))
    {
    }
    const MappedSampling& sampling() const
    {
        return sampling_;
    }

private:
    MappedSampling sampling_;
};

// mappedFlowRate (mappedFlowRateFvPatchVectorField, TypeName "mappedFlowRate"): a fixedValue U whose updateCoeffs takes
// the flux `nbrPhi` on the faces the mappedPatch samples, U = -phi_nbr/magSf, and sets n*U, or n*U/rho_b where `phi` is a
// mass flux (.C:107-182). The mesh patch must be a mappedPatch (refCast at :119); the solver resolves the sampled faces and
// keeps the value (DeviceSimpleSolver::updateMappedFlowRateU)
class MappedFlowRatePatchField : public FixedValuePatchField<vector>
{
public:
    MappedFlowRatePatchField(
        const FvPatch& p,
        bool uniform,
        vector uval,
        std::vector<vector> vals)
        : FixedValuePatchField<vector>(p, uniform, uval, std::move(vals))
    {
    }
};

// outletMappedUniformInlet (outletMappedUniformInletFvPatchField, TypeName "outletMappedUniformInlet"): a fixedValue whose
// updateCoeffs, once a time index, sets the patch uniform to the sum over its outlets of the outlet's flux-weighted mean
// value times `fraction` plus `offset` (the face-area mean, without either, when the outlet's net flux is not positive),
// plus `uniformValue` (.C:291-419). Carried on U with phi the solver's own; the solver keeps the value
// (DeviceSimpleSolver::updateOutletMappedU). Each outlet's history of (time, value) pairs is process state
// (outletMapHistories), seeded here from the file's mapField and mapTime.
class OutletMappedUniformInletPatchField : public FixedValuePatchField<vector>
{
public:
    struct Outlet
    {
        std::string name;
        // offsets_, fractions_ and timeDelays_ (.C:116-150, Function1::NewIfPresent), each evaluated at the update's
        // time (.C:326-374); null when absent: no offset, fraction 1, no delay
        std::shared_ptr<const Function1Of<scalar>> fraction;
        std::shared_ptr<const Function1Of<vector>> offset;
        std::shared_ptr<const Function1Of<scalar>> timeDelay;
        scalar fractionAt(scalar t) const
        {
            return fraction ? fraction->value(t) : scalar(1);
        }
        vector offsetAt(scalar t) const
        {
            return offset ? offset->value(t) : vector{0, 0, 0};
        }
        scalar timeDelayAt(scalar t) const
        {
            return timeDelay ? timeDelay->value(t) : scalar(0);
        }
    };
    OutletMappedUniformInletPatchField(
        const FvPatch& p,
        bool uniform,
        vector uval,
        std::vector<vector> vals,
        std::vector<Outlet> outlets,
        std::shared_ptr<const Function1Of<vector>> uniformValue)
        : FixedValuePatchField<vector>(p, uniform, uval, std::move(vals)),
          outlets_(std::move(outlets)),
          uniformValue_(std::move(uniformValue))
    {
    }
    const std::vector<Outlet>& outlets() const
    {
        return outlets_;
    }
    // uniformValuePtr_ (.C:68-76, PatchFunction1::NewIfPresent): added to the outlets' sum at the update (.C:404-411);
    // null when absent
    const std::shared_ptr<const Function1Of<vector>>& uniformValue() const
    {
        return uniformValue_;
    }

private:
    std::vector<Outlet> outlets_;
    std::shared_ptr<const Function1Of<vector>> uniformValue_;
};

// mappedMixed (mappedMixedFvPatchField, TypeName "mappedMixed") and mappedMixedField (mappedMixedFieldFvPatchField,
// TypeName "mappedMixedField") on U: a mixed condition whose updateCoeffs sets refValue to the sampled patch's cells
// (mappedPatchFieldBase::mappedInternalField, mappedPatchFieldBase.C:819-850), refGrad to zero and valueFraction to
// nbrKDelta/(nbrKDelta + myKDelta), each side's patch deltaCoeffs times the weight field's cells when one is named
// (mappedPatchFieldBase.C:889-940; mappedMixedFvPatchField.C:178-215, mappedMixedFieldFvPatchField.C:136-173). The two
// differ in where the sampling comes from (the mesh patch, a mappedPatch; or the condition's own dictionary) and in their
// construction: mappedMixed reads `value` and keeps it, taking refValue = value, refGrad 0 and valueFraction 1 unless the
// file carries mixed's three entries (mappedMixedFvPatchField.C:73-89); mappedMixedField is mixed's dictionary
// constructor, the three entries required and the value their blend with the cells (mixedFvPatchField.C:113-137). The
// solver resolves the sampled faces and makes the update (DeviceSimpleSolver::updateMapped2U).
class MappedMixedPatchField : public MixedPatchField<vector>
{
public:
    MappedMixedPatchField(
        const FvPatch& p,
        std::vector<vector> refValue,
        std::vector<vector> readValue,
        std::vector<scalar> valueFraction,
        bool ownSampling,
        MappedSampling sampling,
        std::string weightField)
        : MixedPatchField<vector>(p, /*uniform=*/false, vector{0, 0, 0}, std::move(refValue), /*velocitySign=*/true,
                                  /*freestream=*/false, std::move(readValue)),
          ownSampling_(ownSampling),
          sampling_(std::move(sampling)),
          weightField_(std::move(weightField))
    {
        if (ownSampling_)
        {
            // mixed's dictionary constructor evaluates at once (mixedFvPatchField.C:129-136): the blend at the first
            // evaluate with cells
            this->setValueFraction(std::move(valueFraction));
        }
        else
        {
            // mappedMixed's keeps the file's value (readValueEntry MUST_READ, no evaluate)
            this->vf_ = std::move(valueFraction);
        }
    }
    bool ownSampling() const
    {
        return ownSampling_;
    }
    const MappedSampling& sampling() const
    {
        return sampling_;
    }
    const std::string& weightField() const
    {
        return weightField_;
    }
    // the sampled patch's state is the solver's; a topological change would need it re-resolved
    bool autoMapComplete() const override
    {
        return false;
    }

private:
    bool           ownSampling_ = false;
    MappedSampling sampling_;
    std::string    weightField_;
};

// mappedFixedInternalValue (mappedFixedInternalValueFvPatchField) and mappedFixedPushedInternalValue
// (mappedFixedPushedInternalValueFvPatchField) on U: mapped's update (mappedFixedValueFvPatchField.C:114-135), after which
// the first writes the sampled patch's cells into this patch's own cells (mappedFixedInternalValueFvPatchField.C:98-183,
// nearestCell a fatal error there) and the second this patch's new values into them
// (mappedFixedPushedInternalValueFvPatchField.C:98-111). An internal-field write from a boundary update: the solver makes
// both at U's updateCoeffs (DeviceSimpleSolver::updateMapped2U)
class MappedInternalValuePatchField : public MappedFixedValuePatchField
{
public:
    MappedInternalValuePatchField(
        const FvPatch& p,
        bool uniform,
        vector uval,
        std::vector<vector> vals,
        bool setAverage,
        vector average,
        bool pushed)
        : MappedFixedValuePatchField(p, uniform, uval, std::move(vals), setAverage, average),
          pushed_(pushed)
    {
    }
    // true: mappedFixedPushedInternalValue (the patch's own values pushed); false: mappedFixedInternalValue (the sampled
    // patch's cells)
    bool pushed() const
    {
        return pushed_;
    }

private:
    bool pushed_ = false;
};

// mappedVelocityFlux (mappedVelocityFluxFixedValueFvPatchField, TypeName "mappedVelocityFlux"): a fixedValue U whose
// updateCoeffs takes the sampled patch's U values and overwrites this patch's face flux with the sampled patch's
// (mappedVelocityFluxFixedValueFvPatchField.C:141-229). The mesh patch must be a mappedPatch, not in nearestCell mode
// (.C:89-120); the solver resolves the sampled faces and makes the update (DeviceSimpleSolver::updateMapped2U)
class MappedVelocityFluxPatchField : public FixedValuePatchField<vector>
{
public:
    MappedVelocityFluxPatchField(
        const FvPatch& p,
        bool uniform,
        vector uval,
        std::vector<vector> vals)
        : FixedValuePatchField<vector>(p, uniform, uval, std::move(vals))
    {
    }
};

// outletMappedUniformInletHeatAddition (outletMappedUniformInletHeatAdditionFvPatchField, src/thermoTools) on T: a
// fixedValue whose updateCoeffs sets the patch uniform to the outlet's flux-weighted mean T plus Q/(sum(phi)
// average(Cp)), clamped to [TMin, TMax], or to the outlet's area-weighted mean T when its net flux is not above SMALL
// (.C:123-188). Carried with Q a constant; the solver makes the update where the energy equation's fvMatrix constructor
// evaluates T's patch (DeviceSimpleSolver::updateTHeatAddition)
class OutletHeatAdditionPatchField : public FixedValuePatchField<scalar>
{
public:
    OutletHeatAdditionPatchField(
        const FvPatch& p,
        bool uniform,
        scalar uval,
        std::vector<scalar> vals,
        std::string outletPatch,
        scalar Q,
        scalar TMin,
        scalar TMax)
        : FixedValuePatchField<scalar>(p, uniform, uval, std::move(vals)),
          outletPatch_(std::move(outletPatch)),
          Q_(Q),
          TMin_(TMin),
          TMax_(TMax)
    {
    }
    const std::string& outletPatch() const
    {
        return outletPatch_;
    }
    scalar Q() const
    {
        return Q_;
    }
    scalar TMin() const
    {
        return TMin_;
    }
    scalar TMax() const
    {
        return TMax_;
    }

private:
    std::string outletPatch_;
    scalar      Q_ = 0;
    scalar      TMin_ = 0;
    scalar      TMax_ = 5000;
};

