// fv_patch_field.cuh, family wallFunctions:
//     atmospheric z0, the nutTabulated table and kLowRe's entries
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// declared with NutWallLawPatchField below; the base class hands out a pointer to it
struct NutWallLawSpec;

// z0 on an atmospheric wall function's patch (atmEpsilon, atmOmega, atmNutk, atmNut, atmNutU), a PatchFunction1 each of them
// evaluates at its faces and the current time, z0_->value(t) (atmNutkWallFunctionFvPatchScalarField.C:71-72,
// atmEpsilonWallFunctionFvPatchScalarField.C:68-69, atmOmegaWallFunctionFvPatchScalarField.C:66-67,
// atmNutWallFunctionFvPatchScalarField.C:73-74, atmNutUWallFunctionFvPatchScalarField.C:66-67): per face at the time the
// field was read, and the table of time when it is one (the drivers write its value at the current time into their device
// copy once a step)
struct AtmZ0
{
    std::vector<scalar> face;
    Function1 time;
    bool timed = false;
};

// A table-of-time z0 on one patch, for a driver: the run [start, start + count) of its device z0 array the patch's faces take,
// and the table. A table's value is one scalar at a time, so the drivers evaluate it once a step on the host and write it with
// one kernel (deviceApplyAtmZ0, device_kepsilon.cuh)
struct AtmZ0Slot
{
    label     start = 0;
    label     count = 0;
    Function1 fn;
};

// The three forms brae runs: a constant (ConstantField, uniform), a nonuniform list (ConstantField, one value per face) and a
// table of time (UniformValueField over Table), PatchFunction1New.C:93-108 and makePatchFunction1s.C. The field was read from
// its time's directory, whose name is the time OpenFOAM's start-up evaluation sees, so a table is evaluated there. Refused by
// name: a list of another size than the patch (Field.C:258-266's check), a table whose read time is not a time directory, and
// every other Function1 (polynomial, sine, csvFile, a table with another outOfBounds or interpolationScheme, ...).
template <typename T>
inline AtmZ0 atmZ0Faces(
    const FvPatch& p,
    const PatchFieldData<T>& d,
    const std::string& who)
{
    AtmZ0 out;
    const std::size_t n = static_cast<std::size_t>(p.size);
    if (d.hasAblZ0Values && d.unsupportedFunction1 == "z0 nonuniform")
    {
        if (d.ablZ0Values.size() != n)
        {
            throw std::runtime_error(who + "z0 is a nonuniform list of " + std::to_string(d.ablZ0Values.size())
                                     + " values for " + std::to_string(n) + " faces (OpenFOAM's Field size check, "
                                     "Field.C:258-266).");
        }
        out.face = d.ablZ0Values;
        // CONTROL BRAE_CONTROL_ATM_Z0_FIRST_FACE=1: the list's first value on every face, the uniform roughness a port that
        // reads one value runs. Deliberately wrong
        static const bool firstFace = std::getenv("BRAE_CONTROL_ATM_Z0_FIRST_FACE") != nullptr;
        if (firstFace && n > 0)
        {
            std::printf("  *** CONTROL MODE: %sz0's first value on every face. This run is deliberately wrong. ***\n",
                        who.c_str());
            out.face.assign(n, d.ablZ0Values.front());
        }
        return out;
    }
    if (d.hasAblZ0Table && d.unsupportedFunction1 == "z0 table")
    {
        const std::string& path = d.sourcePath;
        const std::size_t slash = path.find_last_of('/');
        const std::size_t before = (slash == std::string::npos || slash == 0) ? std::string::npos
                                                                               : path.find_last_of('/', slash - 1);
        const std::string dir = (slash == std::string::npos) ? std::string()
                              : path.substr(before == std::string::npos ? 0 : before + 1,
                                            slash - (before == std::string::npos ? 0 : before + 1));
        char* end = nullptr;
        const double t0 = dir.empty() ? 0.0 : std::strtod(dir.c_str(), &end);
        if (dir.empty() || end == dir.c_str() || *end != '\0')
        {
            throw std::runtime_error(who + "z0 is a table of time, read from `" + path + "`, whose directory names no time "
                                     "to evaluate it at; refused rather than guess the start time.");
        }
        out.time = d.ablZ0Table;
        out.timed = true;
        out.face.assign(n, d.ablZ0Table.value(static_cast<scalar>(t0)));
        return out;
    }
    if (d.unsupportedFunction1.rfind("z0", 0) == 0)
    {
        throw std::runtime_error(who + "`" + d.unsupportedFunction1 + "` -- brae reads z0 as a constant, a nonuniform list "
                                 "or a table of time (`table (...)`, or `table;` with z0Coeffs values, clamped and linear); "
                                 "refused rather than run another roughness.");
    }
    out.face.assign(n, d.ablZ0);
    return out;
}

// nutTabulatedWallFunction's uniformInterpolationTable as a driver read it from constant/<uPlusTable> (readUPlusTable)
// and attached it to the patch (NutTabulatedPatchField::attachUPlusTable): OpenFOAM's patch holds its table the same way
// (nutUTabulatedWallFunctionFvPatchScalarField.C:150-162)
struct NutTabulatedTable
{
    std::string name;
    UPlusTableCase table;
    std::vector<scalar> data;
};

// kLowReWallFunction's own entries (kLowReWallFunctionFvPatchScalarField.C:91-102): Ceps2 (getCheckOrDefault >= SMALL, 1.9),
// Ck (-0.416), Bk (8.366) and C (11); its Cmu, kappa and E are the patch's wallCoeffs()
struct KLowReSpec
{
    scalar Ceps2 = scalar(1.9);
    scalar Ck = scalar(-0.416);
    scalar Bk = scalar(8.366);
    scalar C = scalar(11.0);
};

