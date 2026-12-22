// fv_patch_field.cuh, family thermal:
//     the thermal, radiation, thermal-coupling, fixedRho (and maxwellSlipU) scopes; the thermal refusals
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// THE THERMAL CONDITIONS OF U09 on T: wallHeatTransfer, externalWallHeatFluxTemperature, lumpedMassWallTemperature and
// totalFlowRateAdvectiveDiffusive (mixed), inletOutletTotalTemperature (inletOutlet) and totalTemperature (fixedValue). Each
// recomputes its coefficients at every update of T's patches from the turbulence model's kappaEff, the flux or U, which a
// driver does where its energy assembly runs (thermal_patch_fields.cuh). A driver that does claims them while it builds T
// (ThermalPatchScope); the factory refuses them by name everywhere else, which would hold the values they were built with.
inline bool& thermalPatchesCarried()
{
    static bool carried = false;
    return carried;
}

struct ThermalPatchScope
{
    ThermalPatchScope()
    {
        thermalPatchesCarried() = true;
    }
    ~ThermalPatchScope()
    {
        thermalPatchesCarried() = false;
    }
    ThermalPatchScope(const ThermalPatchScope&) = delete;
    ThermalPatchScope& operator=(const ThermalPatchScope&) = delete;
};

// maxwellSlipU on U, by the same rule: built only where a driver recomputes it (rhoSimpleFoam's, MaxwellSlipScope)
inline bool& maxwellSlipCarried()
{
    static bool carried = false;
    return carried;
}

struct MaxwellSlipScope
{
    MaxwellSlipScope()
    {
        maxwellSlipCarried() = true;
    }
    ~MaxwellSlipScope()
    {
        maxwellSlipCarried() = false;
    }
    MaxwellSlipScope(const MaxwellSlipScope&) = delete;
    MaxwellSlipScope& operator=(const MaxwellSlipScope&) = delete;
};

// THE MARSHAK CONDITIONS ON G, the P1 radiation model's incident radiation: MarshakRadiation and
// MarshakRadiationFixedTemperature (radiationModels' derivedFvPatchFields). Each recomputes refValue and valueFraction at
// every update from the patch temperature (or its own Trad), the model's gammaRad and the patch emissivity
// (MarshakRadiationFvPatchScalarField.C:121-165), which only the P1 model sets (radiationP1_cpp, which claims them while it
// reads G). The factory refuses them by name everywhere else, where they would hold the values they were built with.
inline bool& radiationPatchesCarried()
{
    static bool carried = false;
    return carried;
}

struct RadiationPatchScope
{
    RadiationPatchScope()
    {
        radiationPatchesCarried() = true;
    }
    ~RadiationPatchScope()
    {
        radiationPatchesCarried() = false;
    }
    RadiationPatchScope(const RadiationPatchScope&) = delete;
    RadiationPatchScope& operator=(const RadiationPatchScope&) = delete;
};

// externalWallHeatFluxTemperature: a mixed T that does not fix its value (externalWallHeatFluxTemperatureFvPatchScalar
// Field.H:255-258), so the thermo inverts its T_b from the solved energy (heRhoThermo.C:112-141, hePsiThermo.C the same)
// where every other mixed T keeps the evaluate of the energy assembly
class NonFixingMixedPatchField : public MixedPatchField<scalar>
{
public:
    using MixedPatchField<scalar>::MixedPatchField;
    bool fixesValue() const override { return false; }
};

// The rest of the thermal family of U09, refused by name with the reason: why each is refused; empty for any other type
inline std::string thermalRefusal(const std::string& t)
{
    const std::string coupled = "it couples T to the other side of a baffle through mappedPatchBase, the neighbour's T "
                                "and kappa sampled across the pair at every update; only rhoSimpleFoam's default path "
                                "and rhoCentralFoam's CUDA arm sample that neighbour in their energy (on T, the pair in "
                                "one mesh), and a sampleRegion of another mesh is a multi-region solver's "
                                "(chtMultiRegionFoam)";
    if (t == "compressible::thermalBaffle1D<hConstSolidThermoPhysics>"
        || t == "compressible::thermalBaffle1D<hPowerSolidThermoPhysics>")
    {
        return "a 1-D solid across a baffle pair (thermalBaffle1DFvPatchScalarField.C:98-130, :333-420): " + coupled;
    }
    if (t == "compressible::turbulentTemperatureCoupledBaffleMixed")
    {
        return "a conjugate wall (turbulentTemperatureCoupledBaffleMixedFvPatchScalarField.C:109-117, :305-403): "
               + coupled;
    }
    if (t == "compressible::turbulentTemperatureRadCoupledMixed")
    {
        return "a conjugate wall with radiation (turbulentTemperatureRadCoupledMixedFvPatchScalarField.C:226-235, "
               ":447-776): " + coupled + "; and its qr needs a radiation model these solvers do not have";
    }
    if (t == "humidityTemperatureCoupledMixed")
    {
        return "a condensing conjugate wall (humidityTemperatureCoupledMixedFvPatchScalarField.C:241-250, :420-759): "
               + coupled + "; and it sets the gradient of the specie's mass fraction field, which a pureMixture "
               "thermo does not carry";
    }
    if (t == "outletMachNumberPressure")
    {
        return "its value is set at every update of p from the patch's mean Mach number, p's old time and the choked "
               "branch (outletMachNumberPressureFvPatchScalarField.C:142-242), which only rhoSimpleFoam's and "
               "rhoCentralFoam's drivers make";
    }
    if (t == "supersonicFreestream")
    {
        return "its refValue and valueFraction are set at every update of U, the far field turned by a Prandtl-Meyer "
               "expansion or an oblique wave from pInf, TInf and UInf (supersonicFreestreamFvPatchVectorField.C:155-285), "
               "which only rhoSimpleFoam's and rhoCentralFoam's drivers make";
    }
    if (t == "fixedRho")
    {
        return "rho_b = psi_b p_b on the solver's rho (rhoCentralFoam's BCs, fixedRhoFvPatchScalarField.C:100-113): "
               "only rhoSimpleFoam's default path carries it, on rho, where OpenFOAM holds the patch's value";
    }
    return "";
}

inline bool isThermalPatchType(const std::string& t)
{
    return t == "wallHeatTransfer" || t == "externalWallHeatFluxTemperature" || t == "lumpedMassWallTemperature"
        || t == "totalFlowRateAdvectiveDiffusive" || t == "inletOutletTotalTemperature" || t == "totalTemperature"
        || t == "smoluchowskiJumpT" || t == "fixedIncidentRadiation";
}

// THE COUPLED THERMAL CONDITIONS OF UNIT TBAF on T: each samples the other side of a baffle pair at every update of T's
// patches (thermal_patch_fields.cuh). Kept apart from isThermalPatchType: only rhoSimpleFoam's default path and
// rhoCentralFoam's CUDA arm (rhoCentralControls.cu sharedThermalT, thermal_coupling.cuh) carry these, inside a
// ThermalCouplingScope, and everywhere else the factory refuses them with thermalRefusal's reason, as before.
inline bool isThermalCouplingType(const std::string& t)
{
    return t == "compressible::thermalBaffle1D<hConstSolidThermoPhysics>"
        || t == "compressible::thermalBaffle1D<hPowerSolidThermoPhysics>"
        || t == "compressible::turbulentTemperatureCoupledBaffleMixed"
        || t == "compressible::turbulentTemperatureRadCoupledMixed"
        || t == "humidityTemperatureCoupledMixed";
}

inline bool& thermalCouplingCarried()
{
    static bool carried = false;
    return carried;
}

struct ThermalCouplingScope
{
    ThermalCouplingScope()
    {
        thermalCouplingCarried() = true;
    }
    ~ThermalCouplingScope()
    {
        thermalCouplingCarried() = false;
    }
    ThermalCouplingScope(const ThermalCouplingScope&) = delete;
    ThermalCouplingScope& operator=(const ThermalCouplingScope&) = delete;
};

// fixedRho on the solver's rho, by the same rule: rhoSimpleFoam's default path reads its rho file inside a FixedRhoScope
// and holds the patch's value (DeviceSimpleSolver::setFixedRho); rhoCentralFoam refuses it (thermalRefusal)
inline bool& fixedRhoCarried()
{
    static bool carried = false;
    return carried;
}

struct FixedRhoScope
{
    FixedRhoScope()
    {
        fixedRhoCarried() = true;
    }
    ~FixedRhoScope()
    {
        fixedRhoCarried() = false;
    }
    FixedRhoScope(const FixedRhoScope&) = delete;
    FixedRhoScope& operator=(const FixedRhoScope&) = delete;
};

