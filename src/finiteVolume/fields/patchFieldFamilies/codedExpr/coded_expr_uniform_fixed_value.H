// fv_patch_field.cuh, family codedExpr:
//     uniformFixedValue with an expression uniformValue
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// uniformFixedValue whose uniformValue is `{ type expression; ... }` (OF PatchFunction1Types::PatchExprField):
// a fixedValue whose per-face value is re-evaluated from the registered fields at every updateCoeffs.
// Seeded from the file's `value`, as OpenFOAM's constructor is when the entry carries one
// (uniformFixedValueFvPatchField.C dictionary constructor: readValueEntry, else evaluate()); the factory
// refuses the entry-less form rather than evaluating the expression at construction over fields brae
// has not built yet. Scalar only: the evaluator carries vectors no further than mag().
template <typename T>
class UniformFixedValueExprPatchField : public FixedValuePatchField<T>
{
public:
    // autoMap: TRUE from FixedValuePatchField, correctly. The expression is per-PATCH; the per-face result
    // it writes is values_, which that base maps.
    UniformFixedValueExprPatchField(
        const FvPatch& p,
        bool uniform,
        T uval,
        std::vector<T> vals,
        PatchExprSpec spec)
        : FixedValuePatchField<T>(p, uniform, uval, std::move(vals)), fn_(std::move(spec))
    {}
    void updateFromPatchExpression(const PatchExprContext& ctx, scalar arg) override
    {
        if constexpr (std::is_same<T, scalar>::value)
        {
            // operator== on a fixedValue patch replaces the STORED value (setStoredValues), which the
            // evaluate() that follows in OpenFOAM's Tw.evaluate() then exposes.
            this->setStoredValues(fn_.value(arg, ctx, this->patch_.size));
        }
    }
    const PatchExprFunction1* patchExpression() const override { return &fn_; }
private:
    PatchExprFunction1 fn_;
};

