// fv_patch_field.cuh, family wallFunctions:
//     epsilonWallFunction, the atmospheric epsilon/omega and kLowReWallFunction classes
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// epsilonWallFunction: a zeroGradient boundary value, with the near-wall CELL constrained separately by
// the turbulence model (setValues) and the production there replaced. The class exists only so the model
// can tell which patches carry it -- see isTurbulenceWallFunction above. omegaWallFunction maps here too.
template <typename T>
class EpsilonWallFunctionPatchField : public ZeroGradientPatchField<T>
{
public:
    // autoMap: TRUE from ZeroGradientPatchField, correctly -- this class adds a marker, no state. The
    // near-wall CELL constraint it stands for lives in the turbulence model, not the patch field.
    explicit EpsilonWallFunctionPatchField(const FvPatch& p) : ZeroGradientPatchField<T>(p) {}
    bool isTurbulenceWallFunction() const override { return true; }
    bool assignable() const override { return false; }   // OF: both derive from fixedValue (fixedValueFvPatchField.H:169)
};

// atmEpsilonWallFunction / atmOmegaWallFunction: epsilonWallFunction's and omegaWallFunction's shape (the wall cells
// constrained by the closure, the master/weights of the base class) with the roughness length z0, a PatchFunction1 OpenFOAM
// requires (atmEpsilonWallFunctionFvPatchScalarField.C:172, atmOmegaWallFunctionFvPatchScalarField.C:155), per face
template <typename T>
class AtmTurbulenceWallFunctionPatchField : public EpsilonWallFunctionPatchField<T>
{
public:
    AtmTurbulenceWallFunctionPatchField(
        const FvPatch& p,
        AtmZ0 z0)
        : EpsilonWallFunctionPatchField<T>(p),
          z0_(std::move(z0))
    {
    }
    // a mapped z0 would have to follow the faces (atmEpsilonWallFunctionFvPatchScalarField.C:228-248)
    bool autoMapComplete() const override { return false; }
    const std::vector<scalar>* atmWallZ0() const override { return &z0_.face; }
    const Function1* atmZ0Time() const override { return z0_.timed ? &z0_.time : nullptr; }

private:
    AtmZ0 z0_;
};

// kLowReWallFunction: a fixedValue whose value the closure sets where kEqn is constructed, from k's cells, y and nu_w
// (kLowReWallFunctionFvPatchScalarField.C:138-197); between those it holds what it was given, the file's value at first
template <typename T>
class KLowReWallFunctionPatchField : public FixedValuePatchField<T>
{
public:
    KLowReWallFunctionPatchField(
        const FvPatch& p,
        bool uniform,
        T uval,
        std::vector<T> vals,
        KLowReSpec spec)
        : FixedValuePatchField<T>(p, uniform, uval, std::move(vals)),
          spec_(spec)
    {
    }
    const KLowReSpec* kLowReWall() const override { return &spec_; }

private:
    KLowReSpec spec_;
};

