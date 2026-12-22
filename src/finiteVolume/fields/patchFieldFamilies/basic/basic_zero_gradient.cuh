// fv_patch_field.cuh, family basic:
//     startFromValue over a patch list; zeroGradient, fixedInternalValue, extrapolatedCalculated
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// startFromValue on every patch of a field's patch list (fvPatchField::startFromValue): the file's value back on each
// condition that reads it in OpenFOAM's dictionary constructor and that brae evaluated at construction --
// timeVaryingMappedFixedValue, uniformNormalFixedValue, rotatingWallVelocity -- until the solver's first update of
// the field. Only a driver that hands firstUpdateValues() over at that update may call it (DeviceSimpleSolver's two,
// simpleFoam and pimpleFoam); any other would hold the file's value for good.
template <typename T, typename PatchList>
inline void startMappedFromValue(PatchList& boundary)
{
    for (auto& pf : boundary)
    {
        static_cast<fvPatchField<T>*>(pf.get())->startFromValue();
    }
}

// startFromValue on the patches of a field that keep their file value until its first evaluate
// (fvPatchField::keepsFileValue: uniformFixedGradient, uniformMixed) and on no other: for a driver that holds those on a
// field whose mapped and normal-ramp starts it does not hand over (rhoSimpleFoam's T, held through the energy boundary)
template <typename T, typename PatchList>
inline void startHeldFromValue(PatchList& boundary)
{
    for (auto& pf : boundary)
    {
        fvPatchField<T>* f = static_cast<fvPatchField<T>*>(pf.get());
        if (f->keepsFileValue())
        {
            f->startFromValue();
        }
    }
}

// zeroGradient: boundary value == adjacent internal cell value.
template <typename T>
class ZeroGradientPatchField : public fvPatchField<T>
{
public:
    explicit ZeroGradientPatchField(const FvPatch& p) : fvPatchField<T>(p) {}
    void evaluate(const std::vector<T>& internal) override
    {
        this->value_ = this->patchInternalField(internal);
    }
    bool fixesValue() const override { return false; }
    // the cells' values again
    bool evaluateRepeats() const override { return true; }
    // OF zeroGradientFvPatchField::snGrad() returns a ZERO field (its .H), not a difference between a
    // stored value and the cell: identically zero even when the cell has moved since the last evaluate.
    std::vector<T> snGrad(const std::vector<T>&) const override
    {
        return std::vector<T>(static_cast<std::size_t>(this->patch_.size), T{});
    }
    // no per-face state: the base's map and its zero-gradient fill are the whole of it
    bool autoMapComplete() const override { return true; }

};

// fixedInternalValue: zeroGradient in every coefficient and evaluate (it derives from zeroGradientFvPatchField and adds
// one member, fixedInternalValueFvPatchField.H), and a manipulateMatrix that holds the patch's cells at their current
// values, `matrix.setValues(patch().faceCells(), patchInternalField())` (fixedInternalValueFvPatchField.C:93-101). Only an
// equation that calls fvMatrix::boundaryManipulate (fvMatrix.C:1267-1276) reaches it, and among the equations brae solves
// those are the epsilon and omega equations of the RAS models (kOmegaSSTBase.C:592, kEpsilon.C:267). Everywhere else it is
// zeroGradient exactly. A solver that takes it on epsilon or omega builds the cells' mask with fixedInternalValueCells and
// sets the values there itself; one that does not refuses it by name (refuseFixedInternalValue).
template <typename T>
class FixedInternalValuePatchField : public ZeroGradientPatchField<T>
{
public:
    explicit FixedInternalValuePatchField(const FvPatch& p) : ZeroGradientPatchField<T>(p) {}
};

// 1 on every cell next to one of the field's fixedInternalValue patches, 0 elsewhere: the cells its manipulateMatrix holds.
// Empty when the field has none. CONTROL BRAE_CONTROL_FIXED_INTERNAL_VALUE_UNHELD=1: empty always, the patches run as the
// zeroGradient they derive from (the rows' wrong form)
template <typename T, typename Boundary>
std::vector<label> fixedInternalValueCells(
    const Boundary& boundary,
    const std::vector<FvPatch>& fvp,
    label nCells)
{
    static const bool unheld = std::getenv("BRAE_CONTROL_FIXED_INTERNAL_VALUE_UNHELD") != nullptr;
    std::vector<label> mask;
    if (unheld)
    {
        return mask;
    }
    for (std::size_t pi = 0; pi < boundary.size() && pi < fvp.size(); ++pi)
    {
        if (dynamic_cast<const FixedInternalValuePatchField<T>*>(boundary[pi].get()) == nullptr)
        {
            continue;
        }
        if (mask.empty())
        {
            mask.assign(static_cast<std::size_t>(nCells), 0);
        }
        for (const label c : fvp[pi].faceCells)
        {
            mask[static_cast<std::size_t>(c)] = 1;
        }
    }
    return mask;
}

// A field's fixedInternalValue patch refused where its equation calls boundaryManipulate and the solver does not hold
// the cells: zeroGradient would stand in for OpenFOAM's setValues.
template <typename T, typename Boundary>
void refuseFixedInternalValue(
    const Boundary& boundary,
    const std::vector<FvPatch>& fvp,
    const std::string& field,
    const std::string& where)
{
    for (std::size_t pi = 0; pi < boundary.size() && pi < fvp.size(); ++pi)
    {
        if (dynamic_cast<const FixedInternalValuePatchField<T>*>(boundary[pi].get()) == nullptr)
        {
            continue;
        }
        throw std::runtime_error("brae: patch " + fvp[pi].name + " of " + field + " is fixedInternalValue, whose "
                                 "manipulateMatrix holds the patch's cells at their values in " + field + "'s equation "
                                 "(fixedInternalValueFvPatchField.C:93-101, through boundaryManipulate). " + where
                                 + " does not, and zeroGradient would stand in for it; refused.");
    }
}

// extrapolatedCalculated: a calculated patch whose value is the cell's, a zero gradient. Its dictionary constructor
// ignores `value` and extrapolates (extrapolatedCalculatedFvPatchField.C:54-58), and every evaluate extrapolates again
// before calculated's (:101-113); on nut that is what correctNut's nut_.correctBoundaryConditions() leaves on the patch.
// As a calculated patch it cannot take part in a matrix: calculatedFvPatchField.C:139-201 stops in each coefficient
// function, and so does this one.
template <typename T>
class ExtrapolatedCalculatedPatchField : public ZeroGradientPatchField<T>
{
public:
    using ZeroGradientPatchField<T>::ZeroGradientPatchField;
    std::vector<T> valueInternalCoeffs() const override
    {
        refuseCoeffs("valueInternalCoeffs");
    }
    std::vector<T> valueBoundaryCoeffs() const override
    {
        refuseCoeffs("valueBoundaryCoeffs");
    }
    std::vector<T> gradientInternalCoeffs() const override
    {
        refuseCoeffs("gradientInternalCoeffs");
    }
    std::vector<T> gradientBoundaryCoeffs() const override
    {
        refuseCoeffs("gradientBoundaryCoeffs");
    }

private:
    [[noreturn]] void refuseCoeffs(const char* what) const
    {
        throw std::runtime_error(
            std::string("brae: patch '") + this->patch_.name + "' is extrapolatedCalculated, and " + what + " cannot be "
            "called for a calculated patch field: the field cannot be solved for with this condition (OpenFOAM stops the "
            "same way, calculatedFvPatchField.C).");
    }
};

