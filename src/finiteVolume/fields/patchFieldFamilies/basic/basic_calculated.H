// fv_patch_field.cuh, family basic:
//     the read-and-hold value base and calculated
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// Shared storage + read-and-hold value() for the OF calculated / inletOutlet / outletInlet /
// pressureInletOutletVelocity / mixed family, they differ ONLY in which device category (bcCategory) claims the
// face; value_[i] is the same uniform-or-per-face read value (= refValue). Each OF-named subclass below stays a
// distinct type so OpenFOAM developers still read them 1:1 against OF's fvPatchField hierarchy.
template <typename T>
class ExtrapolatedValuePatchField : public fvPatchField<T>
{
public:
    ExtrapolatedValuePatchField(
        const FvPatch& p,
        bool uniform,
        T uval,
        std::vector<T> vals)
        : fvPatchField<T>(p), uniform_(uniform), uniformValue_(uval), values_(std::move(vals)) { evaluate({}); }
    void evaluate(const std::vector<T>&) override                  // value() = the read value (OF calculated-style)
    {
        for (label i = 0; i < this->patch_.size; ++i)
            this->value_[i] = refValue(i);
    }
    std::vector<T> refValues() const override
    {
        std::vector<T> r(this->patch_.size);
        for (label i = 0; i < this->patch_.size; ++i) r[i] = refValue(i);
        return r;
    }
    bool fixesValue() const override { return false; }
protected:
    T refValue(label i) const { return uniform_ ? uniformValue_ : (values_.empty() ? T{} : values_[i]); }

public:
    // OF writes `this->refValue() = ...`; the turbulent inlets do it every updateCoeffs.
    void setRefValues(std::vector<T> v) { uniform_ = false; values_ = std::move(v); }
    // `values_` is what evaluate() writes the boundary from, so it is mapped beside the value. A UNIFORM
    // patch has none and needs none.
    bool autoMapComplete() const override { return true; }
    void autoMap(const FvPatchFieldMapping& pm, const std::vector<T>& internal) override
    {
        fvPatchField<T>::autoMap(pm, internal);
        if (!uniform_) mapFieldThrough(values_, pm, T{});
    }
    void setStoredValues(std::vector<T> v) override
    {
        setRefValues(std::move(v));
        evaluate({});
    }

protected:
    bool           uniform_;
    T              uniformValue_;
    std::vector<T> values_;
};

// calculated: value is read from file and kept (used by e.g. nut interior/empty patches).
template <typename T>
class CalculatedPatchField : public ExtrapolatedValuePatchField<T>
{
public:
    // autoMap: TRUE from ExtrapolatedValuePatchField, correctly. OpenFOAM's calculated has no data at all --
    // its value IS the field -- so mapping the value is the whole of it; brae maps values_ as well because it
    // keeps the file's per-face list apart from the evaluated value. This is the type every re-read of a
    // brae-written derived field comes back as, so it is the restart path's map, not the refine loop's.
    using ExtrapolatedValuePatchField<T>::ExtrapolatedValuePatchField;   // read-and-hold value(); OF calculatedFvPatchField
    int bcCategory() const override { return 2; }
};

