// fv_patch_field.cuh, family wallFunctions:
//     the nut wall functions
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// nutTabulatedWallFunction: a `calculated` value as far as the matrix is concerned (nutWallFunction's fixedValue base,
// whose operator= the field assignment does not reach), recomputed by the closure's correctNut from the table its driver
// attaches. Until one is attached nutTabulated() is null, and a closure that does not read it is refused by the factory
// (carriesNutTabulated)
template <typename T>
class NutTabulatedPatchField : public CalculatedPatchField<T>
{
public:
    NutTabulatedPatchField(
        const FvPatch& p,
        bool valueUniform,
        const T& uniformValue,
        const std::vector<T>& values,
        const std::string& tableName)
        : CalculatedPatchField<T>(p, valueUniform, uniformValue, values),
          tableName_(tableName)
    {
    }
    const std::string* uPlusTableName() const override { return &tableName_; }
    const NutTabulatedTable* nutTabulated() const override { return attached_ ? &table_ : nullptr; }
    void attachUPlusTable(
        const UPlusTableCase& table,
        const std::vector<scalar>& data)
    {
        table_.name = tableName_;
        table_.table = table;
        table_.data = data;
        attached_ = true;
    }
private:
    std::string tableName_;
    bool attached_ = false;
    NutTabulatedTable table_;
};

// nutUSpaldingWallFunction: a `calculated` value as far as the matrix is concerned, but one the turbulence
// model has to recompute from the velocity every correctNut rather than overwrite. Same shape as the
// device's deviceBoundaryNutSpalding; this only makes the patch identifiable on the host.
template <typename T>
class NutUSpaldingPatchField : public CalculatedPatchField<T>
{
public:
    // autoMap: TRUE from ExtrapolatedValuePatchField via CalculatedPatchField, correctly: the Spalding
    // inversion is recomputed from U and y at every correct(), nothing per-face is kept here.
    using CalculatedPatchField<T>::CalculatedPatchField;
    // with the patch's own Newton controls (nutUSpaldingWallFunctionFvPatchScalarField.C:256-257), which every evaluation of the
    // law on this patch takes (spaldingNutValue)
    NutUSpaldingPatchField(
        const FvPatch& p,
        bool valueUniform,
        const T& uniformValue,
        const std::vector<T>& values,
        scalar tolerance,
        label maxIter)
        : CalculatedPatchField<T>(p, valueUniform, uniformValue, values), tolerance_(tolerance), maxIter_(maxIter)
    {
    }
    bool isNutUSpalding() const override { return true; }
    scalar nutUTolerance() const override { return tolerance_; }
    label nutUMaxIter() const override { return maxIter_; }

private:
    scalar tolerance_ = 0.01;
    label maxIter_ = 10;
};

// nutkRoughWallFunction: a wall nut the model writes (setValue) at every correctNut, like nutkWallFunction,
// but one that CARRIES HISTORY -- calcNut limits the new value to [0.5, 2]*max(the previous value, nu_w)
// (nutkRoughWallFunctionFvPatchScalarField.C:101-114), and the first call reads the case file's `value`.
// So evaluate() keeps value_ rather than re-reading the file, as OpenFOAM's fixedValue-derived class does
// (its evaluate changes no value; only updateCoeffs' operator== does): an evaluate between two correctNuts
// must not reset the history. autoMap is NOT complete -- Ks, Cs and the history would need mapping, which
// OpenFOAM does (.C:211-235) and nothing here does -- so a refining mesh refuses it by name.
template <typename T>
class NutkRoughPatchField : public CalculatedPatchField<T>
{
public:
    NutkRoughPatchField(
        const FvPatch& p,
        bool uniform,
        T uval,
        std::vector<T> vals,
        std::vector<scalar> Ks,
        std::vector<scalar> Cs)
        : CalculatedPatchField<T>(p, uniform, uval, std::move(vals)), Ks_(std::move(Ks)), Cs_(std::move(Cs))
    {}
    void evaluate(const std::vector<T>&) override {}
    // the base setter writes the file list and then evaluate()s it into value_; with evaluate() keeping
    // value_ that would store nothing, so the value is written here directly
    void setStoredValues(std::vector<T> v) override
    {
        this->setRefValues(v);
        this->value_ = std::move(v);
    }
    bool autoMapComplete() const override { return false; }
    const std::vector<scalar>* nutkRoughKs() const override { return &Ks_; }
    const std::vector<scalar>* nutkRoughCs() const override { return &Cs_; }

private:
    std::vector<scalar> Ks_;
    std::vector<scalar> Cs_;
};

// atmNutkWallFunction: as far as the matrix and every evaluate are concerned the `calculated` patch it always was
// here, which the drivers that compute its wall nut themselves (simpleFoam's kBasedWallNut, from the reader's z0)
// keep reading. It also CARRIES what OpenFOAM's dictionary constructor reads (atmNutkWallFunctionFvPatchScalarField
// .C:150-160): z0, a PatchFunction1 brae reads as a uniform value and holds per face, and boundNut, so the kOmegaSST
// closures can run calcNut on the patch itself. autoMap is NOT complete -- z0 would need mapping (.C:192-203) -- so a
// refining mesh refuses it by name.
template <typename T>
class AtmNutkWallFunctionPatchField : public CalculatedPatchField<T>
{
public:
    AtmNutkWallFunctionPatchField(
        const FvPatch& p,
        bool uniform,
        T uval,
        std::vector<T> vals,
        AtmZ0 z0,
        bool boundNut)
        : CalculatedPatchField<T>(p, uniform, uval, std::move(vals)),
          z0_(std::move(z0)),
          boundNut_(boundNut)
    {
    }
    bool autoMapComplete() const override { return false; }
    const std::vector<scalar>* atmNutkZ0() const override { return &z0_.face; }
    const Function1* atmZ0Time() const override { return z0_.timed ? &z0_.time : nullptr; }
    bool atmNutkBoundNut() const override { return boundNut_; }

private:
    AtmZ0 z0_;
    bool boundNut_;
};

// What the dictionary constructors of the three velocity-based wall nuts read, with OpenFOAM's defaults:
//   nutURoughWallFunction  roughnessHeight, roughnessConstant, roughnessFactor (MUST_READ), maxIter 10, tolerance 1e-4
//                          (nutURoughWallFunctionFvPatchScalarField.C:277-281)
//   atmNutWallFunction     z0 (a PatchFunction1, MUST_READ), z0Min SMALL (atmNutWallFunctionFvPatchScalarField.C:165-174)
//   atmNutUWallFunction    z0 (MUST_READ), boundNut true (atmNutUWallFunctionFvPatchScalarField.C:152-153)
// `kind` is the NutWall code of nut_wall_function.cuh (7, 8, 9; 3, 4 for nutUWallFunction and nutLowReWallFunction, which
// read none of the entries here; 1 and 2 for nutUSpaldingWallFunction, maxIter 10 and tolerance 0.01 by default, and
// nutUBlendedWallFunction, blendN); z0 is the uniform value brae reads, per face.
// atmNutUWallFunction's boundNut as its dictionary constructor reads it, true by default
// (atmNutUWallFunctionFvPatchScalarField.C:152), for every driver that builds the law: the factory's NutWallLawSpec and
// the legacy drivers' NutWallLawCase (turbulence_setup.cuh). CONTROL BRAE_CONTROL_ATMNUTU_BOUNDNUT_DEFAULT=1: `boundNut
// false` runs as true, the wall nut bounded at zero where the law makes it negative (:93-96). Deliberately wrong
inline bool atmNutUBoundNut(
    bool has,
    bool value,
    const std::string& patch)
{
    const bool b = has ? value : true;
    static const bool asDefault = std::getenv("BRAE_CONTROL_ATMNUTU_BOUNDNUT_DEFAULT") != nullptr;
    if (asDefault && !b)
    {
        std::printf("  *** CONTROL MODE: atmNutUWallFunction on `%s` runs boundNut true, its default, where the case says "
                    "false. This run is deliberately wrong. ***\n", patch.c_str());
        return true;
    }
    return b;
}

struct NutWallLawSpec
{
    int    kind = 0;
    scalar roughnessHeight = 0;
    scalar roughnessConstant = 0;
    scalar roughnessFactor = 0;
    label  maxIter = 10;
    scalar tolerance = 1.0e-4;
    std::vector<scalar> z0;
    // z0 a table of time (atmZ0Faces): z0 above holds its value at the time the field was read
    Function1 z0Time;
    bool   z0Timed = false;
    scalar z0Min = 1.0e-15;
    bool   boundNut = true;
    // nutUBlendedWallFunction's exponent n, 4 by default (nutUBlendedWallFunctionFvPatchScalarField.C:173); kind 2
    scalar blendN = 4;
};

// The three of them: `calculated` to the matrix and to every evaluate, like nutUWallFunction, the closure writing the wall
// nut at each correctNut. None keeps history (each calcNut is a function of U, k and y alone). autoMap is NOT complete for
// the two atm ones -- z0 would need mapping -- so a refining mesh refuses them by name.
template <typename T>
class NutWallLawPatchField : public CalculatedPatchField<T>
{
public:
    NutWallLawPatchField(
        const FvPatch& p,
        bool uniform,
        T uval,
        std::vector<T> vals,
        NutWallLawSpec spec)
        : CalculatedPatchField<T>(p, uniform, uval, std::move(vals)),
          spec_(std::move(spec))
    {
    }
    bool autoMapComplete() const override { return spec_.z0.empty(); }
    const NutWallLawSpec* nutWallLaw() const override { return &spec_; }
    const Function1* atmZ0Time() const override { return spec_.z0Timed ? &spec_.z0Time : nullptr; }

private:
    NutWallLawSpec spec_;
};

// nutUSpaldingWallFunction with its law said: NutUSpaldingPatchField (the SA closures' isNutUSpalding and the Newton
// controls) that also answers nutWallLaw() with kind 1 (NutWall::Spalding) and the same maxIter and tolerance, so a
// kOmegaSST closure that dispatches on the patch runs Spalding's law there. The law starts from the face's own nut
// (nutUSpaldingWallFunctionFvPatchScalarField.C:135, :145), so a closure writes it with setStoredValues: it has to
// survive every later evaluate, as OpenFOAM's operator== keeps it.
template <typename T>
class NutUSpaldingLawPatchField : public NutUSpaldingPatchField<T>
{
public:
    NutUSpaldingLawPatchField(
        const FvPatch& p,
        bool valueUniform,
        const T& uniformValue,
        const std::vector<T>& values,
        scalar tolerance,
        label maxIter)
        : NutUSpaldingPatchField<T>(p, valueUniform, uniformValue, values, tolerance, maxIter)
    {
        spec_.kind = 1;
        spec_.tolerance = tolerance;
        spec_.maxIter = maxIter;
    }
    const NutWallLawSpec* nutWallLaw() const override { return &spec_; }

private:
    NutWallLawSpec spec_;
};

