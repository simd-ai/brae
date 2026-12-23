// fv_patch_field.cuh, family wallFunctions:
//     WallFunctionScope and what it carries
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// The wall functions whose update lives in a turbulence closure: kLowReWallFunction sets k's wall value where kEqn is
// constructed, atmEpsilonWallFunction and atmOmegaWallFunction set the wall cells' epsilon (omega) and G over y + z0, and
// nutTabulatedWallFunction's nut comes from a table in constant/ that the driver reads. carriesNutkRough is read by the
// legacy drivers' wall-nut selector (selectNutWall) rather than the factory: the factory builds nutkRoughWallFunction for
// every driver, and those whose closures do not carry its history refuse it there.
// The factory builds them only while a driver whose closure makes that update holds a WallFunctionScope naming them; every
// other driver is refused by name at the read, rather than handed a fixedValue held at its file value or the smooth wall's
// epsilon (omega) under the atmospheric name.
enum WallFunctionCarried : unsigned
{
    carriesKLowRe = 1u,
    carriesAtmEpsilonOmega = 2u,
    carriesNutTabulated = 4u,
    carriesNutkRough = 8u,
    // the thermal conditions on alphat whose updateCoeffs runs at alphat_.correctBoundaryConditions() in correctNut
    // (alphat_wall_function.cuh): built as fixedValue patches whose value the closure sets
    carriesAlphatJayatilleke = 16u,
    carriesConvectiveHeatTransfer = 32u,
    // a sublayer blender other than the condition's own default on nutkWallFunction, nutUWallFunction, epsilonWallFunction
    // or omegaWallFunction (wallFunctionBlenders): carried by the closures that blend per face (makePatchField)
    carriesWallBlending = 64u
};

// The types above, by name, for `brae capabilities` and `brae check`: built only where a WallFunctionScope names them, which
// the three drivers DeviceSimpleSolver runs (simpleFoam, pimpleFoam, rhoSimpleFoam) open
inline bool isDeviceSimpleWallFunction(const std::string& t)
{
    return t == "kLowReWallFunction" || t == "atmEpsilonWallFunction" || t == "atmOmegaWallFunction"
        || t == "nutTabulatedWallFunction";
}

inline unsigned& wallFunctionCarried()
{
    static unsigned carried = 0;
    return carried;
}

struct WallFunctionScope
{
    explicit WallFunctionScope(unsigned carried)
        : previous_(wallFunctionCarried())
    {
        wallFunctionCarried() = carried;
    }
    ~WallFunctionScope()
    {
        wallFunctionCarried() = previous_;
    }
    WallFunctionScope(const WallFunctionScope&) = delete;
    WallFunctionScope& operator=(const WallFunctionScope&) = delete;

private:
    unsigned previous_;
};

