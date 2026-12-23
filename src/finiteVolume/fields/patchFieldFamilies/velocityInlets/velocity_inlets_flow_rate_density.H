// fv_patch_field.cuh, family velocityInlets:
//     the density a mass flow rate divides by
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// What a mass rate divides by: a positive constant, or the registered field whose patch values the driver hands it
struct FlowRateDensity
{
    scalar      constant = 0;
    std::string field = "rho";
};

// flowRateInletVelocity's and flowRateOutletVelocity's density under a mass rate: the registered volScalarField `rho` names
// (.C:215-221 and :199-205), or where the database has none the constant rhoInlet|rhoOutlet (.C:223-233 and :207-217).
// The constant, positive, where the name is one no solver field carries; else the field: the solver's registered `rho`
// (the driver's density, as before; also for `none`, the volumetric branch, .C:208 and :192, which reads none), or one the
// driver carries (carriedDensityFields). A constant c scales every sum the update forms (gSum(rho*magSf) = c gSum(magSf),
// gSum(rho*magSf*nUp) = c gSum(magSf*nUp), and the clip c E > 0.5 F is E > 0.5 F/c), so the caller builds the
// volumetric update at the rate F/c.
// A name brae cannot tell is unregistered is refused, never taken as the constant: the solver's own (the driver's list),
// a field the case's time directory holds, an old-time or previous-iteration copy (`_0`, `PrevIter`), a model-scoped or
// temporary field (`:` or `(`), and the transported fields of every turbulence and thermo model (a model the fixture
// did not run registers its own). MEASURED (local OpenFOAM v2412, tests/bc_rows/rows_vfuv.py): `rho rhoInf` with the
// constant against the default's registered rho on rhoSimpleFoam, interFoam and rhoCentralFoam. CONTROL
// BRAE_CONTROL_FLOWRATE_RHO_NAME_AS_RHO=1: such a name (a constant's or a carried field's) read as the default `rho`,
// which is the constant itself where the solver registers no rho (simpleFoam, pimpleFoam); CONTROL
// BRAE_CONTROL_FLOWRATE_RHO_NAME_AS_NONE=1: a constant's name read as `none`, the mass rate taken as a volumetric one.
inline FlowRateDensity flowRateDensity(
    const FvPatch& p,
    const PatchFieldData<vector>& d,
    scalar constant,
    const char* constantKey)
{
    FlowRateDensity out;
    if (!d.flowRateIsMass || d.flowRateRhoName.empty() || d.flowRateRhoName == "rho" || d.flowRateRhoName == "none")
    {
        return out;
    }
    const std::string& name = d.flowRateRhoName;
    const std::string who = "brae: " + d.type + " on patch " + p.name + " names `rho " + name + "`";
    static const bool asRho = std::getenv("BRAE_CONTROL_FLOWRATE_RHO_NAME_AS_RHO") != nullptr;
    const std::vector<std::string>& carried = carriedDensityFields();
    if (std::find(carried.begin(), carried.end(), name) != carried.end())
    {
        if (asRho)
        {
            std::fprintf(stderr, "CONTROL MODE (BRAE_CONTROL_FLOWRATE_RHO_NAME_AS_RHO): %s on patch %s reads `rho %s` as "
                         "the default `rho`.\n", d.type.c_str(), p.name.c_str(), name.c_str());
            return out;
        }
        out.field = name;
        return out;
    }
    const std::vector<std::string>& reg = registeredScalarFields();
    if (reg.empty())
    {
        throw std::runtime_error(who + "; this driver does not say which fields it registers, and OpenFOAM divides the "
                                 "mass rate by that field's patch values where the database holds one.");
    }
    static const std::vector<std::string> modelFields = {
        "p", "p_rgh", "T", "e", "h", "he", "k", "epsilon", "omega", "nut", "nuTilda", "nu", "kl", "kt", "ReThetat",
        "gammaInt", "v2", "f", "alphat", "mut", "rho", "psi", "mu", "alpha", "kappa", "Cp", "Cv", "gh", "c", "muEff",
        "rPsi", "rhoE", "nu1", "nu2", "nuSgs", "delta", "y", "yPlus", "G", "R"};
    bool known = std::find(reg.begin(), reg.end(), name) != reg.end()
              || std::find(modelFields.begin(), modelFields.end(), name) != modelFields.end()
              || name.find(':') != std::string::npos
              || name.find('(') != std::string::npos
              || (name.size() > 2 && name.compare(name.size() - 2, 2, "_0") == 0)
              || name.find("PrevIter") != std::string::npos
              || name.rfind("alpha.", 0) == 0;
    if (!known && !d.sourcePath.empty())
    {
        std::error_code ec;
        const std::filesystem::path dir = std::filesystem::path(d.sourcePath).parent_path();
        known = std::filesystem::exists(dir / name, ec) || std::filesystem::exists(dir / (name + ".gz"), ec);
    }
    if (known)
    {
        throw std::runtime_error(who + ", a field this solver registers or may register; OpenFOAM divides the mass rate "
                                 "by that field's patch values (flowRateInletVelocityFvPatchVectorField.C:215-221, "
                                 "flowRateOutletVelocityFvPatchVectorField.C:199-205), and brae hands this condition "
                                 "the solver's `rho` and the fields the driver carries only (carriedDensityFields).");
    }
    if (!(constant > 0))
    {
        throw std::runtime_error(who + ", which this solver does not register, and gives no positive " + constantKey
                                 + ": OpenFOAM stops at the first update (\"Did not find registered density field " + name
                                 + " and no constant density '" + constantKey + "' specified\", flowRateInletVelocity"
                                 "FvPatchVectorField.C:225-231, flowRateOutletVelocityFvPatchVectorField.C:209-215), or "
                                 "divides by zero at 0.");
    }
    if (asRho)
    {
        std::fprintf(stderr, "CONTROL MODE (BRAE_CONTROL_FLOWRATE_RHO_NAME_AS_RHO): %s on patch %s reads `rho %s` as the "
                     "default `rho`.\n", d.type.c_str(), p.name.c_str(), name.c_str());
        return out;
    }
    static const bool asNone = std::getenv("BRAE_CONTROL_FLOWRATE_RHO_NAME_AS_NONE") != nullptr;
    if (asNone)
    {
        std::fprintf(stderr, "CONTROL MODE (BRAE_CONTROL_FLOWRATE_RHO_NAME_AS_NONE): %s on patch %s reads `rho %s` as "
                     "`none`.\n", d.type.c_str(), p.name.c_str(), name.c_str());
        out.constant = 1;
        return out;
    }
    out.constant = constant;
    return out;
}

