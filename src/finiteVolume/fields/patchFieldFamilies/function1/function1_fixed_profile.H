// fv_patch_field.cuh, family function1:
//     fixedProfile
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// fixedProfile's profile at x (see the factory's branch): a table linear between its bracketing points with the
// weights linearInterpolationWeights::valueWeights forms, (1 - w) v_i + w v_i+1, clamped outside; a polynomial term by
// term per component
template <typename T>
inline T genericProfileValue(
    const PatchFieldData<T>& d,
    scalar x)
{
    if (d.profileIsPolynomial)
    {
        T y{};
        for (const auto& term : d.profilePolynomial)
        {
            if constexpr (std::is_same_v<T, scalar>)
            {
                y = y + term.first * std::pow(x, term.second);
            }
            else if constexpr (std::is_same_v<T, vector>)
            {
                y.x = y.x + term.first.x * std::pow(x, term.second.x);
                y.y = y.y + term.first.y * std::pow(x, term.second.y);
                y.z = y.z + term.first.z * std::pow(x, term.second.z);
            }
            else
            {
                throw std::runtime_error("brae: fixedProfile's polynomial on patch " + d.name + " is carried for "
                                         "scalar and vector fields only.");
            }
        }
        return y;
    }
    const auto& tb = d.profileTable;
    // TableBase::value (TableBase.C:270-294): the table's own outOfBounds or the spline (:69-86), read where TableBase
    // reads them (applyTableKeys), then the interpolation's weights summed as OpenFOAM does -- w0*v0, then each further
    // w*v added (Function1Ops::addProduct: fused, as the aarch64 GCC build of OpenFOAM v2412 fuses it for a scalar and
    // for each component of a vector). The defaults' path this
    // had, (1 - w)*v0 + w*v1 with w = (x - x0)/(x1 - x0), is not linearInterpolationWeights' w0 = (x1 - x)/(x1 - x0)
    const int side = tableBound(d.profileKeys.bounding, tb.front().first, tb.back().first, x, "profile");
    if (side != 0)
    {
        return side < 0 ? tb.front().second : tb.back().second;
    }
    std::vector<scalar> smp(tb.size());
    for (std::size_t i = 0; i < smp.size(); ++i)
    {
        smp[i] = tb[i].first;
    }
    int idx[4];
    scalar w[4];
    const int n = tableWeights(smp, x, d.profileKeys.spline, idx, w);
    if constexpr (std::is_same_v<T, scalar> || std::is_same_v<T, vector>)
    {
        T y = w[0] * tb[static_cast<std::size_t>(idx[0])].second;
        for (int i = 1; i < n; ++i)
        {
            Function1Ops<T>::addProduct(y, w[i], tb[static_cast<std::size_t>(idx[i])].second);
        }
        return y;
    }
    else
    {
        throw std::runtime_error("brae: fixedProfile's table on patch " + d.name + " is carried for scalar "
                                 "and vector fields only.");
    }
}

// fixedProfile: a fixedValue whose face values are profile((dir & Cf) - origin), dir normalised, at construction and
// at every updateCoeffs (fixedProfileFvPatchField.C:72-88, :129-140) -- the same values every time on a static mesh.
// The `value` entry is not read (NO_READ, :71)
template <typename T>
inline std::unique_ptr<fvPatchField<T>> makeFixedProfile(
    const FvPatch& p,
    const PatchFieldData<T>& d)
{
    const scalar magDir = std::sqrt(d.profileDirection.x * d.profileDirection.x
                                    + d.profileDirection.y * d.profileDirection.y
                                    + d.profileDirection.z * d.profileDirection.z);
    if (magDir < scalar(1e-15))
        throw std::runtime_error("brae: patch " + p.name + " is fixedProfile with a zero `direction`, which OpenFOAM "
                                 "stops on (fixedProfileFvPatchField.C:76-81).");
    const vector dir = d.profileDirection * (scalar(1) / magDir);
    if (!d.profileIsPolynomial)
    {
        if (d.profileTable.empty())
            throw std::runtime_error("brae: patch " + p.name + " is fixedProfile with an empty table.");
        for (std::size_t i = 1; i < d.profileTable.size(); ++i)
        {
            if (!(d.profileTable[i].first > d.profileTable[i - 1].first))
                throw std::runtime_error("brae: patch " + p.name + " is fixedProfile with a table whose x is not "
                                         "strictly ascending, which OpenFOAM's TableBase::check stops on.");
        }
    }
    // BRAE_CONTROL_FIXED_PROFILE_FLAT=1: a gate's CONTROL, deliberately wrong -- every face takes the profile at the
    // patch's first face, the variation along the patch left out
    static const bool flat = std::getenv("BRAE_CONTROL_FIXED_PROFILE_FLAT") != nullptr;
    std::vector<T> v(static_cast<std::size_t>(p.size));
    for (label i = 0; i < p.size; ++i)
    {
        const vector& c = p.Cf[flat ? 0 : i];
        const scalar x = dir.x * c.x + dir.y * c.y + dir.z * c.z - d.profileOrigin;
        v[i] = genericProfileValue<T>(d, x);
    }
    return std::make_unique<FixedValuePatchField<T>>(p, false, T{}, v);
}

