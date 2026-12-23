// fv_patch_field.cuh, family jump:
//     activeBaffleVelocity
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// activeBaffleVelocity and activePressureForceBaffleVelocity (activeBaffleVelocityFvPatchVectorField,
// activePressureForceBaffleVelocityFvPatchVectorField): U zero on a wall whose faces a cyclic pair shares, and an open
// fraction that updateCoeffs moves once a time index -- by the sign of the pressure force across the pair, or once the
// pair's pressure difference has passed a threshold -- splitting the faces' starting areas between the wall
// (1 - fraction) and the pair (fraction). The dictionary constructors (activeBaffleVelocity...C:86-113,
// activePressureForceBaffleVelocity...C:88-126) read p ("p"), cyclicPatch, openFraction, openingTime and
// maxOpenFractionDelta, and orientation, or minThresholdValue, forceBased and opening; never the value (NO_READ, then
// operator=(Zero)). The update and the areas are the driver's (active_baffle_velocity_cpp.cuh); the factory builds the
// patch only under a GenericUpdateScope naming it.
class ActiveBaffleVelocityPatchField : public FixedValuePatchField<vector>
{
public:
    struct Controls
    {
        bool pressureForce = false;
        std::string pName = "p";
        std::string cyclicPatch;
        label orientation = 0;
        scalar openFraction = 0;
        scalar openingTime = 0;
        scalar maxOpenFractionDelta = 0;
        scalar minThresholdValue = 0;
        bool forceBased = false;
        bool opening = false;
    };
    ActiveBaffleVelocityPatchField(
        const FvPatch& p,
        Controls c)
        : FixedValuePatchField<vector>(p, true, vector{0, 0, 0}, {}),
          c_(std::move(c))
    {
    }
    const Controls& controls() const { return c_; }
    // the open fraction as the driver's last update left it, for a driver that writes U's patches from the patch objects
    // (interFoam's writer): unset until the first update, when the dictionary's stands
    struct State
    {
        bool set = false;
        scalar openFraction = 0;
    };
    State& state() { return s_; }
    const State& state() const { return s_; }

private:
    Controls c_;
    State s_;
};

