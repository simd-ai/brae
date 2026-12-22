// fv_patch_field.cuh, family genericUpdate:
//     GenericUpdateScope and what it carries
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// The conditions above whose updates a driver makes (fixedMeanOutletInlet, copiedFixedValue, fixedShearStress,
// fluxCorrectedVelocity, and rotatingPressureInletOutletVelocity's refValue): the factory builds them only while a driver
// that makes the update holds a GenericUpdateScope naming them, so a driver that does not is never handed one to hold at
// its file value. fixedMean keeps its older rule: built as a fixedValue, refused by the drivers that do not maintain it
// (frozen_bc_guard.cuh).
enum GenericUpdateCarried : unsigned
{
    carriesFixedMeanOutletInlet = 1u,
    carriesCopiedFixedValue = 2u,
    carriesFixedShearStress = 4u,
    carriesFluxCorrectedVelocity = 8u,
    // rotatingPressureInletOutletVelocity built as the pressureInletOutletVelocity it derives from, its refValue the
    // rotation's tangential velocity: a driver whose pressureInletOutletVelocity update forms the directionMixed value
    // from that refValue (deviceUpdatePressureInletOutletVelocity's directionMixed form)
    carriesRotatingPiov = 16u,
    carriesPressurePIDControl = 32u,
    // swirlFanVelocity on U: a driver that forms its jump from the named pressure's two sides and carries it in U's
    // gradients and written patch (DeviceSimpleSolver's simpleFoam and pimpleFoam; interFoam's p_rgh)
    carriesSwirlFanVelocity = 64u,
    // supersonicFreestream on U: a mixed whose refValue and valueFraction its updateCoeffs sets from p's, psi's and T's
    // patch values (supersonicFreestreamFvPatchVectorField.C:155-285), set by rhoSimpleFoam's DeviceSimpleSolver and
    // rhoCentralFoam's CUDA arm (mach_number_patch_fields.cuh)
    carriesSupersonicFreestream = 128u,
    // activeBaffleVelocity and activePressureForceBaffleVelocity on U: a driver that moves the open fraction at U's
    // first update of a time index and the areas of the wall and the pair with it (DeviceSimpleSolver's three drivers,
    // interFoam's device loop, rhoCentralFoam's CUDA arm)
    carriesActiveBaffle = 256u
};

inline unsigned& genericUpdateCarried()
{
    static unsigned carried = 0;
    return carried;
}

struct GenericUpdateScope
{
    explicit GenericUpdateScope(unsigned carried)
        : previous_(genericUpdateCarried())
    {
        genericUpdateCarried() = carried;
    }
    ~GenericUpdateScope()
    {
        genericUpdateCarried() = previous_;
    }
    GenericUpdateScope(const GenericUpdateScope&) = delete;
    GenericUpdateScope& operator=(const GenericUpdateScope&) = delete;

private:
    unsigned previous_;
};

