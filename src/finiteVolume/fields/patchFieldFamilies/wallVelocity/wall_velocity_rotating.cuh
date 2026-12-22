// fv_patch_field.cuh, family wallVelocity:
//     rotatingWallVelocity
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// rotatingWallVelocity (rotatingWallVelocityFvPatchVectorField.C updateCoeffs): the wall velocity of a
// solid rotation about `axis` through `origin`, less its component normal to the face,
//     Up = -omega*((Cf - origin) ^ axis/|axis|),   value = Up - n*(n & Up)
// A fixedValue whose updateCoeffs reassigns it from the patch's CURRENT face centres and normals; brae
// has no separate updateCoeffs for it, so every evaluate recomputes it, which with a constant omega is
// the same value wherever the geometry stands still. The dictionary constructor runs updateCoeffs when
// the file writes no `value` (:62-66), so the value exists from construction.
class RotatingWallVelocityPatchField : public FixedValuePatchField<vector>
{
public:
    // autoMap: TRUE from FixedValuePatchField, correctly. The origin, axis and omega are per-patch; the
    // per-face velocity is recomputed from the CURRENT face centres and normals at every evaluate() below
    // (which is where brae puts what OpenFOAM does in updateCoeffs), so nothing per-face is carried.
    RotatingWallVelocityPatchField(
        const FvPatch& p,
        const vector& origin,
        const vector& axis,
        scalar omega)
        : FixedValuePatchField<vector>(p, false, vector{0, 0, 0}, wallVelocity(p, origin, axis, omega)),
          origin_(origin),
          axis_(axis),
          omega_(omega)
    {
        this->value_ = wallVelocity(p, origin, axis, omega);
    }

    // ...AND THE FORM THAT STARTS FROM THE FILE'S OWN `value`, which is what OpenFOAM does when the entry is
    // there: `if (!this->readValueEntry(dict)) { updateCoeffs(); }`
    // (rotatingWallVelocityFvPatchVectorField.C:62-68) -- it reads the written value and does NOT compute, so
    // that value stands until the first updateCoeffs of the run. brae puts updateCoeffs in evaluate() below, and
    // a driver evaluates U as soon as it is built, so the value is put back by startFromValue() where the driver
    // hands the first update over at its first assembly (the two DeviceSimpleSolver drivers); any other driver
    // starts from the wall velocity, as it did. A written value used to be REFUSED by name, which stopped
    // RAS/mixerVesselAMI, whose `shaft` patch has one.
    RotatingWallVelocityPatchField(
        const FvPatch& p,
        const vector& origin,
        const vector& axis,
        scalar omega,
        bool fileUniform,
        const vector& fileUniformValue,
        std::vector<vector> fileValues)
        : FixedValuePatchField<vector>(p, fileUniform, fileUniformValue, fileValues),
          origin_(origin),
          axis_(axis),
          omega_(omega),
          startValue_(fileUniform ? std::vector<vector>(static_cast<std::size_t>(p.size), fileUniformValue)
                                  : std::move(fileValues))
    {
    }
    void evaluate(const std::vector<vector>& internal) override
    {
        // setStoredValues stores the new values and then evaluates, which lands back here: the inner
        // call is the fixedValue's own evaluate of the values just stored
        if (storing_)
        {
            FixedValuePatchField<vector>::evaluate(internal);
            return;
        }
        storing_ = true;
        this->setStoredValues(wallVelocity(this->patch_, origin_, axis_, omega_));
        storing_ = false;
        // the update has replaced the file's value (startFromValue)
        startPending_ = false;
    }

    // The file's `value` until the first update (fvPatchField::startFromValue). MEASURED on the bc_rows channel (the top
    // wall turning, value (0 0 0)): simpleFoam p 3.3e-06 and pimpleFoam nut 1.6e-05 from OpenFOAM at step 20 with the
    // wall velocity from the start, 2e-11 with the value entry set to it (Arrhenius 6698956, 6700367).
    // CONTROL BRAE_CONTROL_START_VALUE_EVALUATED=1: the wall velocity from the start, as before.
    void startFromValue() override
    {
        static const bool atConstruction = std::getenv("BRAE_CONTROL_START_VALUE_EVALUATED") != nullptr;
        if (atConstruction || startPending_ || startValue_.size() != static_cast<std::size_t>(this->patch_.size))
        {
            return;
        }
        firstUpdate_ = wallVelocity(this->patch_, origin_, axis_, omega_);
        storing_ = true;
        this->setStoredValues(startValue_);
        storing_ = false;
        startPending_ = true;
    }
    bool startPending() const override { return startPending_; }
    const std::vector<vector>& firstUpdateValues() const override
    {
        return startPending_ ? firstUpdate_ : this->value();
    }

private:
    bool storing_ = false;
    static std::vector<vector> wallVelocity(
        const FvPatch& p,
        const vector& origin,
        const vector& axis,
        scalar omega)
    {
        const vector a = axis/mag(axis);
        std::vector<vector> v(static_cast<std::size_t>(p.size));
        for (label i = 0; i < p.size; ++i)
        {
            const std::size_t k = static_cast<std::size_t>(i);
            const vector up = (-omega)*cross(p.Cf[k] - origin, a);
            const vector& n = p.nf[k];
            v[k] = up - n*dot(n, up);
        }
        return v;
    }
    vector origin_;
    vector axis_;
    scalar omega_;
    std::vector<vector> startValue_;    // the `value` entry, empty when the file has none
    std::vector<vector> firstUpdate_;   // the wall velocity, while the file's value stands (startPending_)
    bool startPending_ = false;
};

