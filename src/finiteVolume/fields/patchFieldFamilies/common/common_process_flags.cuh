// fv_patch_field.cuh, family common:
//     the factory's process flags and registered fields
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// Every patch-field type makePatchFieldImpl has a branch for, and the one list of them: the factory refuses any other type
// before its chain, so this list is what the compiled factory takes, and `brae capabilities` / `brae check` print and consult
// it rather than a list of their own. tests/brae_patch_types_vs_factory.py holds the two equal (a branch whose name is missing
// here, or a name here with no branch, is a FAIL). A branch may still refuse a listed type on its entries -- totalPressure with
// psi, pressureInletOutletVelocity with tangentialVelocity, a non-constant Function1 -- or always
// (patchFieldTypesAlwaysRefused): those refusals stay in the branch, where `brae check --setup` reaches them.
// exprFixedValue and exprMixed are built only in a process whose driver evaluates their expressions at every update
// (setupExprBCs, expr_bc_setup.cuh): gpuSimpleFoam, gpuPimpleFoam and gpuRhoSimpleFoam set this before they read their
// fields. Anywhere else the patch would hold its file value for the run, so the factory refuses the type by name there.
inline bool& patchExpressionsEvaluated()
{
    static bool evaluated = false;
    return evaluated;
}

// CONTROL BRAE_CONTROL_FREESTREAM_SEED_HALF=1: freestreamVelocity's and freestreamPressure's valueFraction 0.5 until their
// first update, as MixedPatchField seeds it, in place of the dictionary constructors' 1 and 0 (the factory below); interFoam's
// seedFreestreamValueFraction and rhoCentralFoam's device seed take it too. The fail-proof of the freestream restart rows
inline bool freestreamSeedHalf()
{
    static const bool half = std::getenv("BRAE_CONTROL_FREESTREAM_SEED_HALF") != nullptr;
    if (half)
    {
        static bool said = false;
        if (!said)
        {
            said = true;
            std::fprintf(stderr, "CONTROL MODE (BRAE_CONTROL_FREESTREAM_SEED_HALF): freestreamVelocity and freestreamPressure "
                                 "start from valueFraction 0.5\n");
        }
    }
    return half;
}

// The fields whose freestream patches' `freestreamBC` timeVaryingMappedFixedValue a driver re-evaluates at every update of the
// field when its boundaryData holds more than one time (OpenFOAM evaluates the sub-condition at every updateCoeffs,
// freestreamFvPatchField.C:178-182, and MappedFile::value interpolates the table in the run's time, MappedFile.C:655-757).
// A driver that does names them before it reads the field; anywhere else such a table is refused by name, since the
// refValue would hold its value at the start for the run.
inline std::vector<std::string>& freestreamBCTableFields()
{
    static std::vector<std::string> fields;
    return fields;
}

// The volScalarFields the running solver registers, for the conditions that look a density up by name and take a constant
// where the database has none (flowRateInletVelocityFvPatchVectorField.C:215-233, flowRateOutletVelocity...C:199-217).
// Each driver names them before it reads U: what OpenFOAM v2412's own solver held at every update of U's patches on the
// row fixtures (MEASURED locally, a codedFixedValue printing db().sortedNames("volScalarField"); each driver cites its
// list). Empty: the driver has not said, and a name other than `rho` or `none` is refused.
inline std::vector<std::string>& registeredScalarFields()
{
    static std::vector<std::string> names;
    return names;
}

// ...and the registered ones besides `rho` a driver hands these conditions' update as the density they name, its patch
// values at each update as OpenFOAM's registry holds them there (rhoSimpleFoam's thermo:rho under heRhoThermo,
// DeviceSimpleSolver::thermoRhoBoundary). Empty: only `rho`.
inline std::vector<std::string>& carriedDensityFields()
{
    static std::vector<std::string> names;
    return names;
}

