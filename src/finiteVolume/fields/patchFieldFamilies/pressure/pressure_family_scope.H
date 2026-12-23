// fv_patch_field.cuh, family pressure:
//     PressureFamilyScope and what it carries
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// THE PRESSURE FAMILY OF U11: what a driver must evaluate for the factory to build it. totalPressure's high-speed branch
// (psi named, totalPressureFvPatchScalarField.C:175-197), rotatingTotalPressure's rotation, plenumPressure's and
// syringePressure's state: each is carried by the drivers that evaluate it and refused by the factory on every other. A
// driver that carries one sets it while it builds its pressure (PressureFamilyScope), so a driver that does not is never
// handed one.
enum PressureFamilyCarried : unsigned
{
    carriesTotalPressurePsi = 1u,
    carriesRotatingTotalPressure = 2u,
    carriesPlenumPressure = 4u,
    carriesSyringePressure = 8u,
    // fixedJump, uniformJump and porousBafflePressure on a pair the driver does not couple on the host
    // (JumpPlaceholderPatchField): DeviceSimpleSolver carries their jump
    carriesJumpCyclic = 16u,
    // U10's conditions that read the mixture's rho, the phase fraction or g at every update -- prghPressure,
    // prghTotalPressure, alphaFixedPressure and phaseHydrostaticPressure on p_rgh, interstitialInletVelocity on U:
    // interFoam's loops update them (updatePrghPressure, updateFromAlphaPatch); no other driver does
    carriesPhaseConditions = 32u,
    // outletMachNumberPressure on p: its value from the patch's mean Mach number, p's old time and U's patch values at
    // every update (outletMachNumberPressureFvPatchScalarField.C:142-242), set by rhoSimpleFoam's DeviceSimpleSolver and
    // rhoCentralFoam's CUDA arm (mach_number_patch_fields.cuh)
    carriesOutletMachNumber = 64u,
    // the p this driver builds is kinematic (dimPressure/dimDensity: simpleFoam's, pimpleFoam's): totalPressure's
    // updateCoeffs takes its incompressible branch there and never reads psi (totalPressureFvPatchScalarField.C:203-207),
    // though the constructor still requires gamma once psi is named (:66). On a dimPressure p without
    // carriesTotalPressurePsi (interFoam's p_rgh) a named psi is looked up (:181) and refused
    carriesKinematicPressure = 128u
};

inline unsigned& pressureFamilyCarried()
{
    static unsigned carried = 0;
    return carried;
}

inline bool totalPressurePsiCarried()
{
    return (pressureFamilyCarried() & carriesTotalPressurePsi) != 0;
}

inline bool kinematicPressureBuilt()
{
    return (pressureFamilyCarried() & carriesKinematicPressure) != 0;
}

// the start time syringePressure's constructor evaluates its value at (db().time().value(), syringePressureFvPatch
// ScalarField.C:70), for the factory: set by PressureFamilyScope, and asked for only when a syringePressure is built --
// a caller may build its fields from a directory a time does not name (interfoam_createfields' restart-index copy)
inline std::function<scalar()>& pressureFamilyStartTimeOf()
{
    static std::function<scalar()> t;
    return t;
}

inline scalar pressureFamilyStartTime()
{
    if (!pressureFamilyStartTimeOf())
    {
        throw std::runtime_error("brae: the start time of a pressure-family condition was asked for outside a "
                                 "PressureFamilyScope");
    }
    return pressureFamilyStartTimeOf()();
}

struct PressureFamilyScope
{
    PressureFamilyScope(
        unsigned carried,
        scalar startTime)
    {
        pressureFamilyCarried() = carried;
        pressureFamilyStartTimeOf() = [startTime]()
        {
            return startTime;
        };
    }
    PressureFamilyScope(
        unsigned carried,
        std::function<scalar()> startTimeOf)
    {
        pressureFamilyCarried() = carried;
        pressureFamilyStartTimeOf() = std::move(startTimeOf);
    }
    ~PressureFamilyScope()
    {
        pressureFamilyCarried() = 0;
        pressureFamilyStartTimeOf() = nullptr;
    }
    PressureFamilyScope(const PressureFamilyScope&) = delete;
    PressureFamilyScope& operator=(const PressureFamilyScope&) = delete;
};

