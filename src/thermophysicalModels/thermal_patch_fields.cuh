#pragma once
// thermal_patch_fields.cuh -- the T conditions whose coefficients OpenFOAM recomputes at every update of T's patches,
// for the drivers that carry them (the factory builds them only inside a ThermalPatchScope, fv_patch_field.cuh):
//
//   wallHeatTransfer                  mixed, refValue Tinf, valueFraction 1/(1 + kappaEff deltaCoeffs/alphaWall)
//                                     (src/thermoTools/derivedFvPatchFields/wallHeatTransfer/
//                                      wallHeatTransferFvPatchScalarField.C:139-166)
//   externalWallHeatFluxTemperature   mixed, by its mode: power, flux, or a heat-transfer coefficient with solid layers and
//                                     radiation to the ambient (externalWallHeatFluxTemperatureFvPatchScalarField.C:
//                                     302-458)
//   lumpedMassWallTemperature         mixed at valueFraction 1, the wall a lumped mass whose temperature the heat it gives
//                                     the gas moves once a time step (lumpedMassWallTemperatureFvPatchScalarField.C:
//                                     153-212); its value is its state
//   totalFlowRateAdvectiveDiffusive   mixed, refValue massFluxFraction, valueFraction 1/(1 + alphaEff deltaCoeffs magSf/
//                                     |phi|) (totalFlowRateAdvectiveDiffusiveFvPatchScalarField.C:145-178)
//   totalTemperature                  fixedValue T0/(1 + 0.5 psi (gamma-1)/gamma neg(phi) |U|^2)
//                                     (src/finiteVolume/fields/fvPatchFields/derived/totalTemperature/
//                                      totalTemperatureFvPatchScalarField.C:146-170)
//   inletOutletTotalTemperature       inletOutlet, the same refValue, valueFraction neg(phi)
//                                     (inletOutletTotalTemperatureFvPatchScalarField.C:159-182)
//
// and the coupled ones (unit TBAF), each sampling the other patch of a baffle pair in the same mesh through
// mappedPatchBase (nearestPatchFace; the driver resolves the pair and the face map):
//
//   compressible::turbulentTemperatureCoupledBaffleMixed   mixed, refValue the neighbour's cells, valueFraction
//                                     nbrKDelta/(nbrKDelta + myKDelta), solid layers in kappa (turbulentTemperatureCoupled
//                                     BaffleMixedFvPatchScalarField.C:263-403)
//   compressible::turbulentTemperatureRadCoupledMixed      the same with the layers in KDeltaC and no radiation (turbulent
//                                     TemperatureRadCoupledMixedFvPatchScalarField.C:447-666)
//   humidityTemperatureCoupledMixed   without a mode: a conjugate wall, layers on this side's KDelta (humidityTemperature
//                                     CoupledMixedFvPatchScalarField.C:420-732)
//   compressible::thermalBaffle1D<hConstSolidThermoPhysics>, <hPowerSolidThermoPhysics>   a 1-D solid between the pair,
//                                     its kappa at the mean of the two walls' T (thermalBaffle1DFvPatchScalarField.C:
//                                     190-420)
//
// The driver hands in what OpenFOAM's updateCoeffs reads at the point it runs (ThermalPatchInputs) and applies the
// coefficients in its own energy boundary. readThermalPatch reads each condition's own entry again from the field file
// (the shared reader keeps no slot for them) and refuses by name what is not carried.
#include "fv_patch_field.cuh"
#include "foam_dict.cuh"
#include "function1.cuh"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace brae {

enum class ThermalPatchKind : int
{
    wallHeatTransfer,
    externalPower,
    externalFlux,
    externalCoefficient,
    smoluchowski,
    lumpedMass,
    totalFlowRate,
    totalTemperature,
    inletOutletTotalTemperature,
    coupledBaffle,
    radCoupled,
    humidityCoupled,
    baffle1D,
    fixedIncidentRadiation
};

inline bool isCoupledThermalKind(ThermalPatchKind k)
{
    return k == ThermalPatchKind::coupledBaffle || k == ThermalPatchKind::radCoupled
        || k == ThermalPatchKind::humidityCoupled || k == ThermalPatchKind::baffle1D;
}

// what temperatureCoupledBase::kappa(Tp) returns (temperatureCoupledBase.C:258-416): the turbulence model's kappaEff for
// fluidThermo (:268-282), the kappaValue PatchFunction1 for function (:397-402), and for lookup the patch values of the
// registered field `kappa` names (:347-389): T, the temperature these conditions update (unit VTP), or another registered
// volScalarField whose patch values the driver hands in (lookupField, ThermalPatch::kappaName; unit VFUT)
enum class ThermalKappaMethod : int
{
    fluidThermo,
    function,
    lookupT,
    lookupField
};

struct ThermalPatch
{
    ThermalPatchKind   kind = ThermalPatchKind::wallHeatTransfer;
    std::string        name;
    std::string        type;
    label              bndOffset = 0;
    label              nFaces = 0;
    ThermalKappaMethod kappaMethod = ThermalKappaMethod::fluidThermo;
    std::vector<scalar> kappaValue;      // kappaMethod function, per face
    // ...or, where the condition carries it (fixedIncidentRadiation), kappaValue as an inline `table` of time, which
    // kappa() evaluates at runTime.timeOutputValue() at every update (temperatureCoupledBase.C:397-402)
    bool                kappaTimeVarying = false;
    Function1           kappaTable;
    std::string         kappaName;       // kappaMethod lookup: the field `kappa` names
    // turbulentTemperatureRadCoupledMixed's thermalInertia (:222, :569-644): the wall's heat capacity on both sides
    bool                thermalInertia = false;
    // ...and its useImplicit (:313-317; heThermo.C:86 gives he's patch T's flag): the patch leaves the energy matrix's
    // boundary diagonal and source at the solve (fvScalarMatrix.C:189-214, the global patch id -1) and, on a single-region
    // solver, nothing takes its place (readThermalCoupledPatch has why). The driver reads it at its energy solve
    bool                useImplicit = false;
    std::vector<scalar> Tinf;            // wallHeatTransfer
    // fixedIncidentRadiation: qrIncident (required, :78) and the radiation model's emissivity on the patch, the absorption-
    // emission model's e() (:157-160), which the driver sets from the model (constantAbsorptionEmission: e, uniform)
    std::vector<scalar> qrIncident;
    scalar              radiationEmissivity = -1;
    // ...and the gradient its last update set, which its write() emits (fixedGradientFvPatchField::write, :192)
    std::vector<scalar> lastGradient;
    // the radiative fluxes a condition adds, by the names its entry gives ("none" when absent): qr on its own patch
    // (externalWallHeatFluxTemperature :98, thermalBaffle1D :111, turbulentTemperatureRadCoupledMixed :219,
    // humidityTemperatureCoupledMixed :223) and qrNbr, the neighbour's, mapped (the last two, :218, :222). On
    // rhoSimpleFoam the radiation model's qr (P1.C:66-77), read at the update from its patch values as the model's last
    // calculate() left them; rhoCentralFoam refuses them by name. qrOff and qrNbrOff: where the driver's gathered qr
    // values for this patch and for its neighbour's faces start (DeviceSimpleSolver::setThermalPatches)
    std::string         qrName = "none";
    std::string         qrNbrName = "none";
    label               qrOff = -1;
    label               qrNbrOff = -1;
    // externalWallHeatFluxTemperature's and thermalBaffle1D's relaxation of qr and its state, qrPrevious: zero at the
    // start unless the entry carries it, written and read back (externalWallHeatFluxTemperatureFvPatchScalarField.C:97,
    // :139-149, :313-323, :524-530; thermalBaffle1DFvPatchScalarField.C:106-111, :125-128, :366-374, :435-437)
    scalar              qrRelaxation = 1;
    std::vector<scalar> qrPrevious;
    // externalWallHeatFluxTemperature's relaxation (getOrDefault 1, :95): each update's refValue and valueFraction
    // lerped from the last update's (:311-312, :455-456), in every mode. The state is the mixed condition's own,
    // refValue, refGradient and valueFraction: the constructor's (refValue the `value` entry, refGrad 0, valueFraction 1)
    // or, at a full restart, the entries (:151-162, mixedFvPatchField.C:34-80); each update leaves its result here,
    // which the drivers write (:532-535)
    scalar              relaxation = 1;
    std::vector<scalar> mixedRefValue;
    std::vector<scalar> mixedRefGrad;
    std::vector<scalar> mixedValueFraction;
    std::vector<scalar> alphaWall;
    scalar              Q = 0;           // externalWallHeatFluxTemperature: power
    std::vector<scalar> q;               // ...flux
    std::vector<scalar> h;               // ...coefficient
    scalar              Ta = 0;
    scalar              emissivity = 0;
    scalar              totalSolidRes = 0;
    scalar              Cp = 0;          // lumpedMassWallTemperature
    scalar              mass = 0;
    scalar              massFluxFraction = 1;   // totalFlowRateAdvectiveDiffusive
    std::vector<scalar> T0;              // the total temperatures
    scalar              gamma = 0;
    scalar              accommodationCoeff = 1;   // smoluchowskiJumpT
    std::vector<scalar> Twall;
    // lumpedMassWallTemperature's state: the wall's temperature, its patch value (`scalarField& Tp(*this)`, :160), and the
    // time index it was last moved at (curTimeIndex_, :155-158, :209)
    std::vector<scalar> Tp;
    long                timeIndex = -1;
    // the coupled conditions: this patch's index in the mesh, how it names its neighbour (thermalBaffle1D: from its own
    // entry; the others from the mesh patch's mappedPatchBase), and, once the driver has resolved the pair, the
    // neighbour's entry in the driver's list, its first face in the flat boundary arrays and its face count, the
    // neighbour face each face samples (nearestPatchFace), and where the neighbour's face cells start in the solver's
    // gathered cells (DeviceSimpleSolver::setThermalPatches)
    label               patchIndex = -1;
    std::string         samplePatch;
    std::string         sampleRegion;
    std::string         coupleGroup;
    label               nbrThermal = -1;
    label               nbrPatchIndex = -1;
    label               nbrOffset = 0;
    label               nbrFaces = 0;
    std::vector<label>  nbrMap;
    label               nbrCellOff = 0;
    std::vector<scalar> thicknessLayers;   // the solid layers (scalarLists)
    std::vector<scalar> kappaLayers;
    // thermalBaffle1D: the owner (the lower patch index, :190-198) holds the solid, its thickness and qs; the other side's
    // are the owner's, mapped (:201-291, set by the driver)
    bool                owner = false;
    bool                solidGiven = false;   // the entry carries the solid's sub-dictionaries
    // baffleActivated (getOrDefault true, :101). Off, the patch keeps its constructed coefficients for the whole run:
    // refValue the `value` entry, refGrad 0, valueFraction 0 (:126-135), as updateCoeffs skips :345-416
    bool                baffleActivated = true;
    std::vector<scalar> constructedRefValue;
    std::vector<scalar> thickness;
    std::vector<scalar> qs;
    bool                solidPower = false;   // hPower: exponentialSolidTransport, else constIsoSolidTransport
    scalar              solidKappa = 0;       // kappa, or kappa0
    scalar              solidN0 = 0;
    scalar              solidTref = 0;
};

// The inputs updateCoeffs reads, per face of the patch, as they stand where the driver's energy assembly runs it
struct ThermalPatchInputs
{
    const scalar* Tb = nullptr;          // T's patch values before the update (`*this`)
    const scalar* Tc = nullptr;          // the face cells' T (patchInternalField)
    const scalar* alphaEff = nullptr;    // CpByCpv (alpha_b + alphat_b), heThermo::alphaEff(alphat, patchi) (:882-899)
    scalar        Cp = 0;                // hConst's Cp: kappaEff(patchi) = Cp (alpha_b + alphat_b) (heThermo.C:847-864)
    scalar        CpByCpv = 1;
    const scalar* phi = nullptr;         // the mass flux on the patch
    const scalar* Ux = nullptr;          // U's patch values
    const scalar* Uy = nullptr;
    const scalar* Uz = nullptr;
    const scalar* psi = nullptr;         // thermo:psi's patch values
    const scalar* muB = nullptr;         // thermo:mu's patch values (smoluchowskiJumpT)
    const scalar* rhoB = nullptr;        // the solver's rho on the patch (smoluchowskiJumpT)
    scalar        Pr = 0;                // mixture/transport/Pr as the dictionary gives it (smoluchowskiJumpT)
    const scalar* deltaCoeffs = nullptr;
    const scalar* magSf = nullptr;
    scalar        deltaT = 0;
    long          timeIndex = 0;
    scalar        time = 0;              // runTime.timeOutputValue(): a time-varying kappaValue's argument
    // the coupled conditions: the neighbour (its entry), and its face cells' T, alphaEff, deltaCoeffs and T patch values
    // as they stand at this update, each already mapped onto this patch's faces (value i = the neighbour's at nbrMap[i])
    const ThermalPatch* nbr = nullptr;
    const scalar* TcNbr = nullptr;
    const scalar* alphaEffNbr = nullptr;
    const scalar* deltaCoeffsNbr = nullptr;
    const scalar* TbNbr = nullptr;
    // kappaMethod lookup of a field other than T (lookupField): that field's patch values on this patch and on the
    // neighbour's (mapped), as the registry holds them at this update (patch_.patchField(*ptr), temperatureCoupledBase.C:
    // 355-364)
    const scalar* kappaB = nullptr;
    const scalar* kappaBNbr = nullptr;
    // thermalInertia (turbulentTemperatureRadCoupledMixedFvPatchScalarField.C:569-644): T's old-time patch values
    // (T.oldTime().boundaryField()[patchi], :631), Cp(p_b, Tp) and thermo->rho(patchi) on this patch (:613-620), and the
    // neighbour's Cp(p_b, T_b) and rho on its patch (:583-596), mapped
    const scalar* TpOld = nullptr;
    const scalar* CpB = nullptr;
    const scalar* rhoThermoB = nullptr;
    const scalar* CpNbr = nullptr;
    const scalar* rhoThermoNbr = nullptr;
    // the radiation model's qr on the boundary faces the conditions name it on, gathered (ThermalPatch::qrOff, qrNbrOff;
    // the neighbour's in its own face order, which nbrMap reads)
    const scalar* qr = nullptr;
};

// The coefficients in T (mixedEnergy turns them into he's, mixedEnergyFvPatchScalarField.C:118-129), or, for
// totalTemperature, the value (fixedEnergy, fixedEnergyFvPatchScalarField.C:105-109), and for
// inletOutletTotalTemperature the refValue only (its valueFraction is inletOutlet's neg(phi), which the driver's
// inletOutlet switch sets)
struct ThermalPatchCoeffs
{
    std::vector<scalar> refValue;
    std::vector<scalar> refGrad;
    std::vector<scalar> valueFraction;
};

// constant::physicoChemical::sigma as OpenFOAM forms it (physicoChemicalConstants.C:72-89): sqr(pi)/60 k^4/(hr^3 c^2),
// hr = h/twoPi (universalConstants.C:41-58), from etc/controlDict's DimensionedConstants SICoeffs (k 1.38065e-23,
// h 6.62607e-34, c 2.99792e+08), in its operation order (pow4(s) = sqr(sqr(s)), pow3(s) = s*sqr(s))
inline scalar stefanBoltzmannOpenFOAM()
{
    const scalar pi = 3.14159265358979323846;
    const scalar k = 1.38065e-23;
    const scalar h = 6.62607e-34;
    const scalar c = 2.99792e+08;
    const scalar hr = h/(2.0*pi);
    const scalar C = (pi*pi)/60.0;
    const scalar k4 = (k*k)*(k*k);
    const scalar hr3 = hr*(hr*hr);
    return C*k4/(hr3*(c*c));
}

inline scalar thermalPow3(scalar s)
{
    return s*(s*s);
}

// One entry's tokens, taken literally (a written file's lists can match a regex key)
inline const std::vector<std::string>* thermalEntry(
    const FoamDict& e,
    const std::string& key)
{
    return literalEntry(e, key);
}

inline std::string thermalTokens(const std::vector<std::string>& v)
{
    std::string out;
    for (const std::string& t : v)
    {
        out += (out.empty() ? "" : " ") + t;
    }
    return out;
}

inline scalar thermalNumber(
    const std::string& s,
    const std::string& who,
    const std::string& key)
{
    try
    {
        std::size_t used = 0;
        const scalar v = std::stod(s, &used);
        if (used == s.size())
        {
            return v;
        }
    }
    catch (const std::exception&)
    {
    }
    throw std::runtime_error(who + "entry '" + key + "' holds `" + s + "` where brae reads a number.");
}

// A scalarField entry (`uniform x` or `nonuniform List<scalar> n (...)`), and the constant forms of a PatchFunction1
// (`constant x`, a bare x) where OpenFOAM reads one: per face. Any other form varies, and is refused rather than frozen.
inline std::vector<scalar> thermalFieldEntry(
    const FoamDict& e,
    const std::string& key,
    label nFaces,
    const std::string& who,
    bool function1)
{
    const std::vector<std::string>* v = thermalEntry(e, key);
    if (!v || v->empty())
    {
        throw std::runtime_error(who + "Required entry '" + key + "' missing.");
    }
    const std::vector<std::string>& t = *v;
    const std::size_t n = static_cast<std::size_t>(nFaces);
    if (t.size() == 2 && (t[0] == "uniform" || (function1 && t[0] == "constant")))
    {
        return std::vector<scalar>(n, thermalNumber(t[1], who, key));
    }
    if (t.size() == 1 && function1)
    {
        return std::vector<scalar>(n, thermalNumber(t[0], who, key));
    }
    if (t[0] == "nonuniform")
    {
        std::vector<scalar> out;
        bool inList = false;
        for (std::size_t i = 1; i < t.size(); ++i)
        {
            if (t[i] == "(")
            {
                inList = true;
                continue;
            }
            if (t[i] == ")")
            {
                break;
            }
            if (inList)
            {
                out.push_back(thermalNumber(t[i], who, key));
            }
        }
        if (out.size() != n)
        {
            throw std::runtime_error(who + "entry '" + key + "' holds " + std::to_string(out.size()) + " values for "
                                     + std::to_string(nFaces) + " faces.");
        }
        return out;
    }
    throw std::runtime_error(who + "entry '" + key + "' is `" + thermalTokens(t) + "`; brae takes a constant here (uniform, "
                             "constant, a bare value or a nonuniform list), where a form that varies would be evaluated "
                             "by OpenFOAM at every update. Refused rather than frozen.");
}

// A Function1 of time in its constant forms (`constant x`, a bare x)
inline scalar thermalConstantEntry(
    const FoamDict& e,
    const std::string& key,
    const std::string& who)
{
    const std::vector<std::string>* v = thermalEntry(e, key);
    if (!v || v->empty())
    {
        throw std::runtime_error(who + "Required entry '" + key + "' missing.");
    }
    const std::vector<std::string>& t = *v;
    if (t.size() == 1)
    {
        return thermalNumber(t[0], who, key);
    }
    if (t.size() == 2 && t[0] == "constant")
    {
        return thermalNumber(t[1], who, key);
    }
    throw std::runtime_error(who + "entry '" + key + "' is `" + thermalTokens(t) + "`; brae takes a constant Function1 here "
                             "(constant, or a bare value), where OpenFOAM evaluates the function at every update. Refused "
                             "rather than frozen.");
}

inline scalar thermalScalarOr(
    const FoamDict& e,
    const std::string& key,
    scalar def,
    const std::string& who)
{
    const std::vector<std::string>* v = thermalEntry(e, key);
    if (!v || v->empty())
    {
        return def;
    }
    if (v->size() != 1)
    {
        throw std::runtime_error(who + "entry '" + key + "' is `" + thermalTokens(*v) + "`, not one number.");
    }
    return thermalNumber(v->front(), who, key);
}

inline std::string thermalWordOr(
    const FoamDict& e,
    const std::string& key,
    const std::string& def)
{
    const std::vector<std::string>* v = thermalEntry(e, key);
    return (v && v->size() == 1) ? v->front() : def;
}

// A switch entry, or `def`: a quoted string stops OpenFOAM (Switch.C:227-246)
inline bool thermalSwitchOr(
    const FoamDict& e,
    const std::string& key,
    const std::string& def)
{
    const std::vector<std::string>* v = thermalEntry(e, key);
    return FoamDict::switchAt(thermalWordOr(e, key, def), key, v && e.leafQuoted(v), v ? e.leafSign(v) : 0);
}

// A list of scalars, `(a b c)` or `n (a b c)` (ListIO.C:210-290)
inline std::vector<scalar> thermalScalarList(
    const FoamDict& e,
    const std::string& key,
    const std::string& who)
{
    const std::vector<std::string>* v = thermalEntry(e, key);
    if (!v)
    {
        throw std::runtime_error(who + "Required entry '" + key + "' missing.");
    }
    std::vector<scalar> out;
    long declared = -1;
    bool inList = false;
    for (const std::string& t : *v)
    {
        // OpenFOAM writes a scalarList entry with its type ahead of the count, `List<scalar> 1(0.02)` (ListIO.C:210-290
        // reads either); a restart reads the written form
        if (!inList && declared < 0 && t == "List<scalar>")
        {
            continue;
        }
        if (t == "(")
        {
            inList = true;
            continue;
        }
        if (t == ")")
        {
            break;
        }
        if (inList)
        {
            out.push_back(thermalNumber(t, who, key));
        }
        else
        {
            declared = static_cast<long>(thermalNumber(t, who, key));
        }
    }
    if (!inList || (declared >= 0 && static_cast<std::size_t>(declared) != out.size()))
    {
        throw std::runtime_error(who + "entry '" + key + "' is `" + thermalTokens(*v) + "`, not a list of numbers.");
    }
    return out;
}

// temperatureCoupledBase's dictionary constructor (temperatureCoupledBase.C:124-196): kappaMethod is required; fluidThermo
// and function are carried. solidThermo and directionalSolidThermo look up a solidThermo (:328-345), which rhoSimpleFoam
// and rhoCentralFoam do not have: OpenFOAM stops at the first update there, and brae refuses the method by name at the
// start. lookup requires `kappa` (:152-162) and takes the patch values of the volScalarField it names, else n & K & n of a
// volSymmTensorField's, else stops (:347-389). These solvers register no volSymmTensorField a case could name; of their
// volScalarFields brae carries T, whose patch values the coupled update already holds on both sides (ThermalPatchInputs
// Tb, TbNbr; unit VTP), and any other name as lookupField: the driver hands in the patch values of the names it carries
// and refuses every other by name at the start (checkThermalKappaLookup; unit VFUT).
// kappaValue's inline `table ((t0 v0) (t1 v1) ...)`: a PatchFunction1 of time (UniformValue over Function1's table,
// PatchFunction1New.C), linear between entries and clamped outside them (TableBase.C:76, function1.cuh)
inline Function1 thermalKappaTable(
    const std::vector<std::string>& t,
    const std::string& who)
{
    std::vector<scalar> numbers;
    int depth = 0;
    for (std::size_t i = 1; i < t.size(); ++i)
    {
        if (t[i] == "(")
        {
            ++depth;
            continue;
        }
        if (t[i] == ")")
        {
            --depth;
            continue;
        }
        if (depth != 2)
        {
            throw std::runtime_error(who + "kappaValue `" + thermalTokens(t) + "`: brae reads the inline table form "
                                     "`table ((t v) ...)` here.");
        }
        numbers.push_back(thermalNumber(t[i], who, "kappaValue"));
    }
    if (depth != 0 || numbers.empty() || numbers.size() % 2 != 0)
    {
        throw std::runtime_error(who + "kappaValue `" + thermalTokens(t) + "` is not a table of (time value) pairs.");
    }
    std::vector<std::pair<scalar, scalar>> pts;
    for (std::size_t i = 0; i < numbers.size(); i += 2)
    {
        pts.emplace_back(numbers[i], numbers[i + 1]);
    }
    return Function1::table(std::move(pts));
}

inline void readThermalKappa(
    ThermalPatch& tp,
    const FoamDict& e,
    const std::string& who,
    bool timeVaryingKappa = false)
{
    const std::vector<std::string>* m = thermalEntry(e, "kappaMethod");
    if (!m || m->size() != 1)
    {
        throw std::runtime_error(who + "Required entry 'kappaMethod' missing (temperatureCoupledBase.C:130).");
    }
    const std::string method = m->front();
    if (method == "fluidThermo")
    {
        tp.kappaMethod = ThermalKappaMethod::fluidThermo;
        return;
    }
    if (method == "function")
    {
        tp.kappaMethod = ThermalKappaMethod::function;
        const std::vector<std::string>* kv = thermalEntry(e, "kappaValue");
        if (timeVaryingKappa && kv && !kv->empty() && kv->front() == "table")
        {
            tp.kappaTimeVarying = true;
            tp.kappaTable = thermalKappaTable(*kv, who);
        }
        else
        {
            tp.kappaValue = thermalFieldEntry(e, "kappaValue", tp.nFaces, who, true);
        }
        // alphaValue is required too (:177-182), though kappa() does not read it
        (void)thermalFieldEntry(e, "alphaValue", tp.nFaces, who, true);
        return;
    }
    if (method == "lookup")
    {
        const std::vector<std::string>* k = thermalEntry(e, "kappa");
        if (!k || k->size() != 1)
        {
            throw std::runtime_error(who + "Did not find entry 'kappa' required for 'kappaMethod' lookup "
                                     "(temperatureCoupledBase.C:152-162).");
        }
        tp.kappaName = k->front();
        tp.kappaMethod = tp.kappaName == "T" ? ThermalKappaMethod::lookupT : ThermalKappaMethod::lookupField;
        return;
    }
    if (method == "solidThermo" || method == "directionalSolidThermo")
    {
        throw std::runtime_error(who + "kappaMethod " + method + " takes kappa from a solidThermo "
                                 "(temperatureCoupledBase.C:328-345), which this solver does not have (OpenFOAM stops "
                                 "at the first update); brae carries fluidThermo, function and lookup of T.");
    }
    throw std::runtime_error(who + "kappaMethod `" + method + "` is not one of fluidThermo, solidThermo, "
                             "directionalSolidThermo, lookup, function (temperatureCoupledBase.C:42-49).");
}

// kappaMethod lookup of a field other than T (temperatureCoupledBase.C:355-364): OpenFOAM takes the patch values of any
// volScalarField the registry holds when the condition updates, n & K & n of a volSymmTensorField's (:367-379), and stops
// when it finds neither (:384-389). The driver carries the patch values of `carried`, each in the state the registry holds
// at its update (unit VFUT); any other name is refused here by name, at the start: a field the solver does not register
// stops OpenFOAM, and one it registers is not handed in
inline void checkThermalKappaLookup(
    const std::vector<ThermalPatch>& thermal,
    const std::vector<std::string>& carried,
    const std::string& solver)
{
    for (const ThermalPatch& tp : thermal)
    {
        if (tp.kappaMethod != ThermalKappaMethod::lookupField)
        {
            continue;
        }
        bool found = false;
        std::string names;
        for (const std::string& c : carried)
        {
            found = found || c == tp.kappaName;
            names += (names.empty() ? "" : ", ") + c;
        }
        if (!found)
        {
            throw std::runtime_error("brae " + solver + ": T patch '" + tp.name + "' (" + tp.type + "): kappaMethod "
                                     "lookup names the field `" + tp.kappaName + "` (kappa). OpenFOAM takes the patch "
                                     "values of a volScalarField of that name if the solver registers one, and stops "
                                     "otherwise (temperatureCoupledBase.C:355-389); brae carries lookup of T, "
                                     + names + " here.");
        }
    }
}

// The solid layers of a coupled condition: thicknessLayers and, with it, kappaLayers (readIfPresent then readEntry,
// turbulentTemperatureCoupledBaffleMixedFvPatchScalarField.C:126-130 and its two siblings); the single PatchFunction1 layer
// (thicknessLayer, kappaLayer) is not carried
inline void readThermalLayers(
    ThermalPatch& tp,
    const FoamDict& e,
    const std::string& who)
{
    if (thermalEntry(e, "thicknessLayer") || thermalEntry(e, "kappaLayer"))
    {
        throw std::runtime_error(who + "a single layer as a PatchFunction1 (thicknessLayer, kappaLayer) is not carried; "
                                 "brae takes the scalarLists thicknessLayers and kappaLayers.");
    }
    if (!thermalEntry(e, "thicknessLayers"))
    {
        return;
    }
    tp.thicknessLayers = thermalScalarList(e, "thicknessLayers", who);
    tp.kappaLayers = thermalScalarList(e, "kappaLayers", who);
    // OpenFOAM indexes kappaLayers by thicknessLayers' index without checking
    if (tp.thicknessLayers.size() != tp.kappaLayers.size())
    {
        throw std::runtime_error(who + "thicknessLayers has " + std::to_string(tp.thicknessLayers.size())
                                 + " entries and kappaLayers " + std::to_string(tp.kappaLayers.size())
                                 + "; OpenFOAM reads kappaLayers at every thicknessLayers index.");
    }
}

// A word entry this solver has one value for
inline void thermalRequireWord(
    const FoamDict& e,
    const std::string& key,
    const std::string& def,
    const std::string& who)
{
    const std::string v = thermalWordOr(e, key, def);
    if (v != def)
    {
        throw std::runtime_error(who + "it names " + key + " `" + v + "`; brae carries `" + def + "` here.");
    }
}

// The coupled conditions' own entries (unit TBAF). The pair itself is resolved by the driver, which has the mesh.
inline void readThermalCoupledPatch(
    ThermalPatch& tp,
    const PatchFieldData<scalar>& d,
    const FoamDict& e,
    const std::string& who)
{
    // the radiative fluxes' names (getOrDefault<word> "none"): the driver hands their patch values to the update, or
    // refuses them where its solver has no radiation model (rhoCentralFoam)
    const auto readQrNames = [&]()
    {
        tp.qrName = thermalWordOr(e, "qr", "none");
        tp.qrNbrName = thermalWordOr(e, "qrNbr", "none");
    };
    if (d.type == "compressible::turbulentTemperatureCoupledBaffleMixed")
    {
        tp.kind = ThermalPatchKind::coupledBaffle;
        readThermalKappa(tp, e, who);
        // Tnbr is required (dict.get<word>, :107)
        const std::vector<std::string>* tn = thermalEntry(e, "Tnbr");
        if (!tn || tn->size() != 1)
        {
            throw std::runtime_error(who + "Required entry 'Tnbr' missing (turbulentTemperatureCoupledBaffleMixedFvPatch"
                                     "ScalarField.C:107).");
        }
        thermalRequireWord(e, "Tnbr", "T", who);
        readThermalLayers(tp, e, who);
        return;
    }
    if (d.type == "compressible::turbulentTemperatureRadCoupledMixed")
    {
        tp.kind = ThermalPatchKind::radCoupled;
        readThermalKappa(tp, e, who);
        thermalRequireWord(e, "Tnbr", "T", who);
        // qrNbr and qr (turbulentTemperatureRadCoupledMixedFvPatchScalarField.C:218-219)
        readQrNames();
        // thermalInertia takes T's old time and the thermo's Cp and rho on both sides (:569-644); useImplicit couples the
        // pair in one matrix (:653-662); verbose and logInterval write their own log (:668-776). The three are read as
        // OpenFOAM reads them, thermalInertia a Switch (:222), verbose a bool (:223) and useImplicit a bool
        // (fvPatchFieldBase.C:109, here :314), and a bool's read is a Switch's (bool.C): every spelling of false runs,
        // where `f`, `0` and the like were refused here as not false
        const auto readSwitch = [&](const char* key)
        {
            try
            {
                return thermalSwitchOr(e, key, "false");
            }
            catch (const std::exception& x)
            {
                throw std::runtime_error(who + x.what() + " (turbulentTemperatureRadCoupledMixedFvPatchScalarField.C:"
                                         "222-223, :314).");
            }
        };
        tp.thermalInertia = readSwitch("thermalInertia");
        // useImplicit on a SINGLE-REGION solver. heThermo gives he's patch T's flag (heThermo.C:86), the energy matrix's
        // checkImplicit names an lduAssembly (fvMatrix.C:321-352), and its solve builds it (fvScalarMatrix.C:189-208,
        // fvMatrix.C:914-974). The assembly adds a face only for a patch whose masterImplicit() holds
        // (lduPrimitiveMeshAssemblyTemplates.C:58-104, :366-430), which for a mapped wall is owner() (mappedWallPolyPatch.H:
        // 261-265), mesh.name() < sampleRegion() (mappedPatchBaseI.H:301-304): false on both sides when the pair samples
        // its own region (coupleGroupIdentifier.C:189, otherRegion = the mesh's name). So no face is added, every bound map
        // stays empty, mixedEnergy::manipulateMatrix loops over none (mixedEnergyFvPatchScalarField.C:166-242), and the
        // implicit patches are left out of addBoundaryDiag and addBoundarySource (global patch id -1, fvMatrix.C:122-221,
        // fvMatrix.H:354-368). fvMatrix::relax still reads their internal coefficients (fvMatrix.C:1102-1246), which is
        // on the matrix as built, before the solve. MEASURED, local OpenFOAM v2412 on the bc_rows plate with
        // lduPrimitiveMeshAssembly debug 3: patchMap 7(0 1 2 3 4 -1 -1), "new Faces : 0", every bound map empty, the
        // face map the identity (rhoSimpleFoam), and patchMap 7(0 1 2 3 4 -1 5) with the master alone implicit
        // (rhoCentralFoam). The source() it forms (:655-664) is read by that empty loop alone; its written values are
        // deltaH's round-off (1e-15, perfectGas). The driver carries the flag at its energy solve
        // (DeviceSimpleSolver::setThermalPatches, rhoCentral::ViscousCorrectors)
        tp.useImplicit = readSwitch("useImplicit");
        // ...but alphaSfDelta() and beta() in that source() take temperatureCoupledBase::alpha (:812-860), which for
        // kappaMethod lookup is the registered field the `alpha` entry names (temperatureCoupledBase.C:505-543, word::null
        // when the entry is absent, :132): OpenFOAM stops there ("Did not find field") without one, and this port does not
        // check a name it is given against the registry
        if (tp.useImplicit
            && (tp.kappaMethod == ThermalKappaMethod::lookupT || tp.kappaMethod == ThermalKappaMethod::lookupField))
        {
            throw std::runtime_error(who + "useImplicit with kappaMethod lookup: its source() takes alpha from the field the "
                                     "`alpha` entry names (turbulentTemperatureRadCoupledMixedFvPatchScalarField.C:655-664, "
                                     "temperatureCoupledBase.C:505-543), where OpenFOAM stops without one; brae carries "
                                     "useImplicit with kappaMethod fluidThermo or function.");
        }
        if (readSwitch("verbose"))
        {
            throw std::runtime_error(who + "verbose on writes the patch's heat balance to a log (:668-776), which brae "
                                     "does not write.");
        }
        if (thermalScalarOr(e, "logInterval", -1, who) > 0)
        {
            throw std::runtime_error(who + "logInterval > 0 writes the patch's heat balance to a log (:668-776), which "
                                     "brae does not write.");
        }
        readThermalLayers(tp, e, who);
        return;
    }
    if (d.type == "humidityTemperatureCoupledMixed")
    {
        tp.kind = ThermalPatchKind::humidityCoupled;
        readThermalKappa(tp, e, who);
        thermalRequireWord(e, "Tnbr", "T", who);
        // qrNbr and qr (humidityTemperatureCoupledMixedFvPatchScalarField.C:222-223)
        readQrNames();
        // a mode makes the side a fluid with a liquid film (:254-305). constantMass reads its film density from the
        // entry `rho`, a scalarField (:272), which the constructor has already read as the density field's NAME
        // (getOrDefault<word>("rho", "rho"), :219): OpenFOAM v2412 stops there, "Entry 'rho' has 1 excess tokens in
        // stream" (MEASURED, local OpenFOAM on the bc_rows rho fixture). The condensing modes look up the specie's mass
        // fraction field and a liquidProperties (:279-305, :505-515), which a pureMixture thermo has not
        const std::string mode = thermalWordOr(e, "mode", "");
        if (!mode.empty())
        {
            throw std::runtime_error(who + "mode `" + mode + "` makes this side a fluid with a liquid film (humidity"
                                     "TemperatureCoupledMixedFvPatchScalarField.C:254-305): constantMass stops OpenFOAM "
                                     "v2412 at construction (its film density `rho` is read as a word first, :219, then "
                                     "as a scalarField, :272), and the condensing modes need the specie's mass fraction "
                                     "and a liquid this solver's thermo does not carry. brae carries the condition "
                                     "without a mode.");
        }
        readThermalLayers(tp, e, who);
        return;
    }
    // thermalBaffle1D: its own mappedPatchBase (NEARESTPATCHFACE, the entry's sampleRegion, samplePatch and coupleGroup,
    // no offset, mappedPatchBase.C:1424-1494), the solid from the owner's entry
    tp.kind = ThermalPatchKind::baffle1D;
    tp.solidPower = d.type == "compressible::thermalBaffle1D<hPowerSolidThermoPhysics>";
    // a bool through Switch (:101): every spelling OpenFOAM takes, anything else its own "Unknown switch" stop
    try
    {
        tp.baffleActivated = thermalSwitchOr(e, "baffleActivated", "true");
    }
    catch (const std::exception& x)
    {
        throw std::runtime_error(who + x.what() + " (thermalBaffle1DFvPatchScalarField.C:101).");
    }
    // qr (:111), qrRelaxation and qrPrevious (:106-110, :125-128): qrPrevious zero unless the entry carries it, whatever
    // qr names. qrRelaxation is read as an INTEGER: getOrDefaultCompat's default is the literal 1 (:109), so the value is
    // an int32, which accepts an integral float and stops on anything else, "Expected integral (int32), found
    // non-integral value" (int32IO.C:126-155; MEASURED, OpenFOAM v2412 on qrRelaxation 0.3, Arrhenius 6896433). The
    // compat name `relaxation` (version 1712) is read where qrRelaxation is absent
    tp.qrName = thermalWordOr(e, "qr", "none");
    {
        const char* key = thermalEntry(e, "qrRelaxation") ? "qrRelaxation" : "relaxation";
        if (thermalEntry(e, key))
        {
            const scalar v = thermalScalarOr(e, key, 1, who);
            const scalar parsed = std::round(v);
            if (std::fabs(v - parsed) > 1.0e-4)
            {
                throw std::runtime_error(who + "Expected integral (int32), found non-integral value " + std::to_string(v)
                                         + " for " + key + " (thermalBaffle1DFvPatchScalarField.C:109, int32IO.C:150).");
            }
            tp.qrRelaxation = parsed;
        }
    }
    tp.qrPrevious = thermalEntry(e, "qrPrevious")
                  ? thermalFieldEntry(e, "qrPrevious", tp.nFaces, who, false)
                  : std::vector<scalar>(static_cast<std::size_t>(tp.nFaces), scalar(0));
    tp.sampleRegion = thermalWordOr(e, "sampleRegion", "");
    tp.samplePatch = thermalWordOr(e, "samplePatch", "");
    tp.coupleGroup = thermalWordOr(e, "coupleGroup", "");
    if (thermalEntry(e, "thickness"))
    {
        tp.thickness = thermalFieldEntry(e, "thickness", tp.nFaces, who, false);
    }
    tp.qs = thermalEntry(e, "qs") ? thermalFieldEntry(e, "qs", tp.nFaces, who, false)
                                  : std::vector<scalar>(static_cast<std::size_t>(tp.nFaces), scalar(0));
    // the solid (solidType(solidDict_), :205): specie, the thermodynamics, rhoConst and the transport, each required
    // where OpenFOAM constructs it; only the transport's kappa enters updateCoeffs (:381-384). On the non-owner side
    // OpenFOAM never constructs it (it asks the owner, :210-222), so the entries are read on whichever side gives them
    const FoamDict* tr = e.subDict("transport");
    if (!tr)
    {
        return;
    }
    const std::string where = tp.solidPower ? "exponentialSolidTransport.C:40-42" : "constIsoSolidTransport.C";
    if (tp.solidPower)
    {
        tp.solidKappa = requiredScalarEntry(*tr, "kappa0", who + "transport: ", where);
        tp.solidN0 = requiredScalarEntry(*tr, "n0", who + "transport: ", where);
        tp.solidTref = requiredScalarEntry(*tr, "Tref", who + "transport: ", where);
    }
    else
    {
        tp.solidKappa = requiredScalarEntry(*tr, "kappa", who + "transport: ", where);
    }
    const FoamDict* sp = e.subDict("specie");
    const FoamDict* th = e.subDict("thermodynamics");
    const FoamDict* eos = e.subDict("equationOfState");
    if (!sp || !th || !eos)
    {
        throw std::runtime_error(who + "the solid needs its specie, thermodynamics and equationOfState sub-dictionaries "
                                 "beside transport, which OpenFOAM constructs it from (solidType(solidDict_), "
                                 "thermalBaffle1DFvPatchScalarField.C:205).");
    }
    (void)requiredScalarEntry(*sp, "molWeight", who + "specie: ", "specie.C");
    (void)requiredScalarEntry(*eos, "rho", who + "equationOfState: ", "rhoConst.C");
    (void)requiredScalarEntry(*th, "Hf", who + "thermodynamics: ", tp.solidPower ? "hPowerThermo.C" : "hConstThermo.C");
    if (tp.solidPower)
    {
        (void)requiredScalarEntry(*th, "C0", who + "thermodynamics: ", "hPowerThermo.C");
        (void)requiredScalarEntry(*th, "n0", who + "thermodynamics: ", "hPowerThermo.C");
        (void)requiredScalarEntry(*th, "Tref", who + "thermodynamics: ", "hPowerThermo.C");
    }
    else
    {
        (void)requiredScalarEntry(*th, "Cp", who + "thermodynamics: ", "hConstThermo.C");
    }
    tp.solidGiven = true;
}

// The condition's own entry, read again from the field file it came from. `value` is the patch's value as built (the
// file's, held until the first update), which lumpedMassWallTemperature starts its wall temperature from.
inline ThermalPatch readThermalPatch(
    const PatchFieldData<scalar>& d,
    const FvPatch& p,
    label bndOffset,
    const std::vector<scalar>& value)
{
    const std::string who = "brae: T patch '" + p.name + "' (" + d.type + "): ";
    const FoamDict e = patchEntryDict(d.sourcePath, p.name, who);
    ThermalPatch tp;
    tp.name = p.name;
    tp.type = d.type;
    tp.bndOffset = bndOffset;
    tp.nFaces = p.size;
    if (value.size() != static_cast<std::size_t>(p.size))
    {
        throw std::runtime_error(who + "its value has " + std::to_string(value.size()) + " entries for "
                                 + std::to_string(p.size) + " faces.");
    }
    if (isThermalCouplingType(d.type))
    {
        readThermalCoupledPatch(tp, d, e, who);
        // thermalBaffle1D's constructor: refValue = *this, the value entry (MUST_READ), whenever the baffle is off (:121,
        // :126-135; with it on, readMixedEntries may restart from the written coefficients instead)
        if (tp.kind == ThermalPatchKind::baffle1D && !tp.baffleActivated)
        {
            tp.constructedRefValue = value;
        }
        return tp;
    }
    // radiation: externalWallHeatFluxTemperature reads qr (below); the conditions of this branch that do not read it are
    // refused with it named, as they were before the radiation model was carried
    const std::string qr = thermalWordOr(e, "qr", "none");
    if (qr != "none" && d.type != "externalWallHeatFluxTemperature")
    {
        throw std::runtime_error(who + "it adds the radiative flux `" + qr + "` (qr), which no radiation model of this "
                                 "solver provides (OpenFOAM stops looking it up); brae carries qr none.");
    }
    if (d.type == "fixedIncidentRadiation")
    {
        // its kappaValue may vary in time: rhoSimpleFoam's thermal update hands the iteration's time (in.time)
        tp.kind = ThermalPatchKind::fixedIncidentRadiation;
        readThermalKappa(tp, e, who, true);
        tp.qrIncident = thermalFieldEntry(e, "qrIncident", p.size, who, false);
        return tp;
    }
    if (d.type == "wallHeatTransfer")
    {
        tp.kind = ThermalPatchKind::wallHeatTransfer;
        tp.Tinf = thermalFieldEntry(e, "Tinf", p.size, who, false);
        tp.alphaWall = thermalFieldEntry(e, "alphaWall", p.size, who, false);
        return tp;
    }
    if (d.type == "externalWallHeatFluxTemperature")
    {
        readThermalKappa(tp, e, who);
        // qrRelaxation (getOrDefault<scalar> 1, :97) and qr (:98); with qr named, qrPrevious from the entry, else zero
        // (:139-149)
        tp.qrName = qr;
        tp.qrRelaxation = thermalScalarOr(e, "qrRelaxation", 1, who);
        if (tp.qrName != "none")
        {
            tp.qrPrevious = thermalEntry(e, "qrPrevious")
                          ? thermalFieldEntry(e, "qrPrevious", p.size, who, false)
                          : std::vector<scalar>(static_cast<std::size_t>(p.size), scalar(0));
        }
        const std::string mode = thermalWordOr(e, "mode", "");
        // relaxation (:95) and the mixed state it lerps from: readMixedEntries' (mixedFvPatchField.C:34-80: refValue
        // present requires the other two), else refValue the value, refGrad 0, valueFraction 1 (:151-162)
        tp.relaxation = thermalScalarOr(e, "relaxation", 1, who);
        if (thermalEntry(e, "refValue"))
        {
            if (!thermalEntry(e, "refGradient") || !thermalEntry(e, "valueFraction"))
            {
                throw std::runtime_error(who + "refValue without refGradient and valueFraction: OpenFOAM requires all "
                                         "three once refValue is there (mixedFvPatchField.C:44-64).");
            }
            tp.mixedRefValue = thermalFieldEntry(e, "refValue", p.size, who, false);
            tp.mixedRefGrad = thermalFieldEntry(e, "refGradient", p.size, who, false);
            tp.mixedValueFraction = thermalFieldEntry(e, "valueFraction", p.size, who, false);
        }
        else
        {
            tp.mixedRefValue = value;
            tp.mixedRefGrad.assign(static_cast<std::size_t>(p.size), scalar(0));
            tp.mixedValueFraction.assign(static_cast<std::size_t>(p.size), scalar(1));
        }
        if (mode == "power")
        {
            tp.kind = ThermalPatchKind::externalPower;
            tp.Q = thermalConstantEntry(e, "Q", who);
        }
        else if (mode == "flux")
        {
            tp.kind = ThermalPatchKind::externalFlux;
            tp.q = thermalFieldEntry(e, "q", p.size, who, true);
        }
        else if (mode == "coefficient")
        {
            tp.kind = ThermalPatchKind::externalCoefficient;
            tp.h = thermalFieldEntry(e, "h", p.size, who, true);
            tp.Ta = thermalConstantEntry(e, "Ta", who);
            tp.emissivity = thermalScalarOr(e, "emissivity", 0, who);
            if (thermalEntry(e, "thicknessLayers"))
            {
                const std::vector<scalar> l = thermalScalarList(e, "thicknessLayers", who);
                const std::vector<scalar> k = thermalScalarList(e, "kappaLayers", who);
                if (l.size() != k.size())
                {
                    throw std::runtime_error(who + "number of layers for thicknessLayers and kappaLayers must be the same "
                                             "(:121-133).");
                }
                // totalSolidRes, :358-369: a layer of no conductivity adds nothing
                for (std::size_t i = 0; i < l.size(); ++i)
                {
                    if (k[i] > 0)
                    {
                        tp.totalSolidRes += l[i]/k[i];
                    }
                }
            }
        }
        else
        {
            throw std::runtime_error(who + "mode `" + mode + "` is not one of power, flux, coefficient (:51-56).");
        }
        return tp;
    }
    if (d.type == "lumpedMassWallTemperature")
    {
        tp.kind = ThermalPatchKind::lumpedMass;
        // kappaMethod lookup, whatever `kappa` names: OpenFOAM v2412 stops at this condition's first update. A registered
        // volScalarField's patch values come back by reference (temperatureCoupledBase.C:363), a const tmp (tmpI.H:94)
        // whose tkappa.ref() (lumpedMassWallTemperatureFvPatchScalarField.C:166-168) aborts, "Attempted non-const
        // reference to const object" (tmpI.H:246); a name nothing registers stops with "Did not find field"
        // (temperatureCoupledBase.C:383-391). MEASURED, local v2412 on the bc_rows channel, rhoSimpleFoam and rhoCentralFoam:
        // `kappa thermo:alpha` the abort, `kappa kappaNotRegistered` the error. Only a volSymmTensorField would run
        // (n & K & n is a new tmp, :378), and these solvers register none. Checked before readThermalKappa, so that what
        // that reader carries for the coupled conditions never reaches this one
        const std::vector<std::string>* km = thermalEntry(e, "kappaMethod");
        if (km && km->size() == 1 && km->front() == "lookup")
        {
            const std::vector<std::string>* kn = thermalEntry(e, "kappa");
            const std::string named = kn && kn->size() == 1 ? "`kappa " + kn->front() + "`" : std::string("no `kappa`");
            throw std::runtime_error(who + "kappaMethod lookup (" + named + "): OpenFOAM v2412 stops at this condition's "
                                     "first update, on a registered volScalarField with \"Attempted non-const reference "
                                     "to const object\" (tkappa.ref() on the const tmp kappa(Tp) returns, temperature"
                                     "CoupledBase.C:363, lumpedMassWallTemperatureFvPatchScalarField.C:168, tmpI.H:246), "
                                     "on any other name with \"Did not find field\" (temperatureCoupledBase.C:383); brae "
                                     "carries fluidThermo here.");
        }
        readThermalKappa(tp, e, who);
        // OpenFOAM v2412 stops here at the first update: `tkappa.ref()` on the tmp kappaFunction1_ returns
        // (lumpedMassWallTemperatureFvPatchScalarField.C:166-168), "Attempted non-const reference to const object"
        // (MEASURED, rhoSimpleFoam and rhoCentralFoam on the bc_rows channel); no run of OpenFOAM's to port
        if (tp.kappaMethod == ThermalKappaMethod::function)
        {
            throw std::runtime_error(who + "kappaMethod function: OpenFOAM v2412 stops at this condition's first update "
                                     "(tkappa.ref() on the const tmp the kappaValue function returns, lumpedMassWall"
                                     "TemperatureFvPatchScalarField.C:166-168); brae carries fluidThermo here.");
        }
        tp.Cp = requiredScalarEntry(e, "Cp", who, "lumpedMassWallTemperatureFvPatchScalarField.C:84");
        tp.mass = requiredScalarEntry(e, "mass", who, "lumpedMassWallTemperatureFvPatchScalarField.C:85");
        tp.Tp = value;
        return tp;
    }
    if (d.type == "smoluchowskiJumpT")
    {
        // smoluchowskiJumpTFvPatchScalarField.C:82-115: U, rho, psi and mu by name, accommodationCoeff required within
        // (SMALL, 2], Twall a field, gamma 1.4 by default; constructed with refValue the value, valueFraction 0
        tp.kind = ThermalPatchKind::smoluchowski;
        const std::pair<const char*, const char*> names[] = {{"U", "U"}, {"rho", "rho"}, {"psi", "thermo:psi"},
                                                             {"mu", "thermo:mu"}};
        for (const auto& nm : names)
        {
            const std::string v = thermalWordOr(e, nm.first, nm.second);
            if (v != nm.second)
            {
                throw std::runtime_error(who + "it names " + nm.first + " `" + v + "`; this solver's is `" + nm.second
                                         + "`.");
            }
        }
        tp.accommodationCoeff = requiredScalarEntry(e, "accommodationCoeff", who,
                                                    "smoluchowskiJumpTFvPatchScalarField.C:90");
        if (std::fabs(tp.accommodationCoeff) < 1.0e-15 || std::fabs(tp.accommodationCoeff) > 2.0)
        {
            throw std::runtime_error(who + "unphysical accommodationCoeff specified(0 < accommodationCoeff <= 1) "
                                     "(smoluchowskiJumpTFvPatchScalarField.C:93-104).");
        }
        tp.Twall = thermalFieldEntry(e, "Twall", p.size, who, false);
        tp.gamma = thermalScalarOr(e, "gamma", 1.4, who);
        return tp;
    }
    if (d.type == "totalFlowRateAdvectiveDiffusive")
    {
        tp.kind = ThermalPatchKind::totalFlowRate;
        const std::string phi = thermalWordOr(e, "phi", "phi");
        if (phi != "phi")
        {
            throw std::runtime_error(who + "it names the flux `" + phi + "`; this solver's mass flux is phi.");
        }
        tp.massFluxFraction = thermalScalarOr(e, "massFluxFraction", 1, who);
        return tp;
    }
    if (d.type == "totalTemperature" || d.type == "inletOutletTotalTemperature")
    {
        tp.kind = d.type == "totalTemperature" ? ThermalPatchKind::totalTemperature
                                               : ThermalPatchKind::inletOutletTotalTemperature;
        const std::string U = thermalWordOr(e, "U", "U");
        const std::string phi = thermalWordOr(e, "phi", "phi");
        const std::string psi = thermalWordOr(e, "psi", "thermo:psi");
        if (U != "U" || phi != "phi" || psi != "thermo:psi")
        {
            throw std::runtime_error(who + "it names U `" + U + "`, phi `" + phi + "` and psi `" + psi + "`; this solver's "
                                     "are U, phi and thermo:psi.");
        }
        tp.gamma = requiredScalarEntry(e, "gamma", who, "totalTemperatureFvPatchScalarField.C:80");
        tp.T0 = thermalFieldEntry(e, "T0", p.size, who, false);
        return tp;
    }
    throw std::runtime_error(who + "not a condition of the thermal family.");
}

// CONTROL BRAE_CONTROL_THERMAL_KAPPA_FUNCTION_AS_FLUID=1: kappaMethod function read as fluidThermo, the kappaValue
// unread (unit VTP)
inline bool thermalKappaFunctionAsFluid()
{
    static const bool asFluid = std::getenv("BRAE_CONTROL_THERMAL_KAPPA_FUNCTION_AS_FLUID") != nullptr;
    return asFluid;
}

// CONTROL BRAE_CONTROL_THERMAL_KAPPA_LOOKUP_AS_FLUID=1: kappaMethod lookup read as fluidThermo, the named field unread
// (unit VTP)
inline bool thermalKappaLookupAsFluid()
{
    static const bool asFluid = std::getenv("BRAE_CONTROL_THERMAL_KAPPA_LOOKUP_AS_FLUID") != nullptr;
    return asFluid;
}

// CONTROL BRAE_CONTROL_THERMAL_KAPPA_LOOKUP_FIELD_AS_T=1: kappaMethod lookup of a field other than T read as lookup of
// T, the named field's patch values unread (unit VFUT)
inline bool thermalKappaLookupFieldAsT()
{
    static const bool asT = std::getenv("BRAE_CONTROL_THERMAL_KAPPA_LOOKUP_FIELD_AS_T") != nullptr;
    return asT;
}

// kappa(Tp) per face (temperatureCoupledBase.C:258-416)
inline scalar thermalKappa(
    const ThermalPatch& tp,
    const ThermalPatchInputs& in,
    std::size_t i)
{
    if (tp.kappaMethod == ThermalKappaMethod::function && !thermalKappaFunctionAsFluid())
    {
        return tp.kappaTimeVarying ? tp.kappaTable.value(in.time) : tp.kappaValue[i];
    }
    // lookup of T: T's patch values as the registry holds them at this update, this patch's own before it moves
    // (patch_.patchField(*ptr), temperatureCoupledBase.C:355-364)
    if (tp.kappaMethod == ThermalKappaMethod::lookupT && !thermalKappaLookupAsFluid())
    {
        return in.Tb[i];
    }
    // ...of another registered field: its patch values the driver handed in
    if (tp.kappaMethod == ThermalKappaMethod::lookupField && !thermalKappaLookupAsFluid())
    {
        if (thermalKappaLookupFieldAsT())
        {
            return in.Tb[i];
        }
        if (!in.kappaB)
        {
            throw std::runtime_error("brae: T patch '" + tp.name + "' (" + tp.type + "): kappaMethod lookup of `"
                                     + tp.kappaName + "` reached the update without that field's patch values.");
        }
        return in.kappaB[i];
    }
    return in.Cp*(in.alphaEff[i]/in.CpByCpv);
}

// The neighbour's kappa (nbrField.kappa(...), temperatureCoupledBase.C:258-416) at this patch's face i: its own method,
// at the neighbour face nbrMap[i]
inline scalar thermalKappaNbr(
    const ThermalPatch& tp,
    const ThermalPatchInputs& in,
    std::size_t i)
{
    if (in.nbr->kappaMethod == ThermalKappaMethod::function && !thermalKappaFunctionAsFluid())
    {
        return in.nbr->kappaValue[static_cast<std::size_t>(tp.nbrMap[i])];
    }
    // ...lookup of T: the neighbour's T patch values as they stand at this update (TbNbr, mapped)
    if (in.nbr->kappaMethod == ThermalKappaMethod::lookupT && !thermalKappaLookupAsFluid())
    {
        return in.TbNbr[i];
    }
    // ...of another registered field: its patch values on the neighbour's patch, mapped
    if (in.nbr->kappaMethod == ThermalKappaMethod::lookupField && !thermalKappaLookupAsFluid())
    {
        if (thermalKappaLookupFieldAsT())
        {
            return in.TbNbr[i];
        }
        if (!in.kappaBNbr)
        {
            throw std::runtime_error("brae: T patch '" + tp.name + "' (" + tp.type + "): its neighbour's kappaMethod "
                                     "lookup of `" + in.nbr->kappaName + "` reached the update without that field's "
                                     "patch values.");
        }
        return in.kappaBNbr[i];
    }
    return in.Cp*(in.alphaEffNbr[i]/in.CpByCpv);
}

// turbulentTemperatureCoupledBaffleMixed::kappa (:263-302): kappa, its KDelta made harmonic with the side's layers
inline scalar thermalKappaLayered(
    scalar k,
    scalar dc,
    const std::vector<scalar>& thicknessLayers,
    const std::vector<scalar>& kappaLayers)
{
    if (thicknessLayers.empty())
    {
        return k;
    }
    scalar KDelta = k*dc;
    KDelta = 1.0/KDelta;
    for (std::size_t l = 0; l < thicknessLayers.size(); ++l)
    {
        KDelta += thicknessLayers[l]/kappaLayers[l];
    }
    KDelta = 1.0/KDelta;
    return KDelta/dc;
}

// The radiation model's qr on this patch's faces (own) or on the neighbour's, mapped onto this patch's (nbrMap,
// mappedPatchBase::distribute), as the update reads it by name (patch().lookupPatchField<volScalarField>(qrName_)); zero
// where the name is none. CONTROL BRAE_CONTROL_THERMAL_QR_IGNORED=1: zero whatever the name, the radiation's flux left
// out of every condition that names it (the rows' wrong form)
inline std::vector<scalar> thermalQr(
    const ThermalPatch& tp,
    const ThermalPatchInputs& in,
    bool neighbour)
{
    static const bool ignored = std::getenv("BRAE_CONTROL_THERMAL_QR_IGNORED") != nullptr;
    const std::size_t n = static_cast<std::size_t>(tp.nFaces);
    std::vector<scalar> qr(n, scalar(0));
    const std::string& name = neighbour ? tp.qrNbrName : tp.qrName;
    if (name == "none" || ignored)
    {
        return qr;
    }
    const label off = neighbour ? tp.qrNbrOff : tp.qrOff;
    if (!in.qr || off < 0 || (neighbour && tp.nbrMap.size() != n))
    {
        throw std::logic_error("brae: T patch '" + tp.name + "' (" + tp.type + ") names the radiative flux `" + name
                               + "` and reached its update without the radiation model's values.");
    }
    for (std::size_t i = 0; i < n; ++i)
    {
        const std::size_t j = neighbour ? static_cast<std::size_t>(tp.nbrMap[i]) : i;
        qr[i] = in.qr[static_cast<std::size_t>(off) + j];
    }
    return qr;
}

// externalWallHeatFluxTemperature's qr (:313-323): lerp(qrPrevious, qr_b, qrRelaxation) = (1 - t) qrPrevious + t qr_b
// (Scalar.H:326-329), which becomes qrPrevious; zero where qr is none, qrPrevious then untouched
inline std::vector<scalar> thermalEwhfQr(
    ThermalPatch& tp,
    const ThermalPatchInputs& in)
{
    std::vector<scalar> qr = thermalQr(tp, in, false);
    if (tp.qrName == "none")
    {
        return qr;
    }
    const scalar t = tp.qrRelaxation;
    for (std::size_t i = 0; i < qr.size(); ++i)
    {
        qr[i] = (scalar(1) - t)*tp.qrPrevious[i] + t*qr[i];
    }
    tp.qrPrevious = qr;
    return qr;
}

// updateCoeffs, the arithmetic of each condition in OpenFOAM's operation order. CONTROL controlSkipLayers drops the
// coefficient mode's solid layers (a fail-proof of thicknessLayers alone); controlNoRadiation its radiation.
inline void thermalPatchCoeffs(
    ThermalPatch& tp,
    const ThermalPatchInputs& in,
    ThermalPatchCoeffs& out)
{
    const std::size_t n = static_cast<std::size_t>(tp.nFaces);
    out.refValue.assign(n, scalar(0));
    out.refGrad.assign(n, scalar(0));
    out.valueFraction.assign(n, scalar(0));
    const scalar VSMALL = 1.0e-300;
    const scalar SMALL = 1.0e-15;
    switch (tp.kind)
    {
        case ThermalPatchKind::wallHeatTransfer:
        {
            // :160-165
            for (std::size_t i = 0; i < n; ++i)
            {
                const scalar kappa = in.Cp*(in.alphaEff[i]/in.CpByCpv);
                out.refValue[i] = tp.Tinf[i];
                out.valueFraction[i] = 1.0/(1.0 + kappa*in.deltaCoeffs[i]/tp.alphaWall[i]);
            }
            break;
        }
        case ThermalPatchKind::fixedIncidentRadiation:
        {
            // gradient() = emissivity*(qrIncident_ - sigma*pow4(*this))/kappa(*this) (:162-167), *this T's patch value as
            // it stands (the last thermo.correct()'s); fixedGradient's, valueFraction 0
            if (tp.radiationEmissivity < 0)
            {
                throw std::logic_error("brae: fixedIncidentRadiation on '" + tp.name + "' reached its update without the "
                                       "radiation model's emissivity.");
            }
            const scalar sigma = stefanBoltzmannOpenFOAM();
            for (std::size_t i = 0; i < n; ++i)
            {
                const scalar T2 = in.Tb[i]*in.Tb[i];
                out.refGrad[i] = tp.radiationEmissivity*(tp.qrIncident[i] - sigma*(T2*T2))/thermalKappa(tp, in, i);
                out.refValue[i] = in.Tb[i];
            }
            break;
        }
        case ThermalPatchKind::externalPower:
        {
            // :326-338: refGrad (Q/gSum(magSf) + qr)/kappa, refValue 293.15 "prevents FPE", valueFraction 0
            const std::vector<scalar> qr = thermalEwhfQr(tp, in);
            scalar area = 0;
            for (std::size_t i = 0; i < n; ++i)
            {
                area += in.magSf[i];
            }
            for (std::size_t i = 0; i < n; ++i)
            {
                out.refGrad[i] = (tp.Q/area + qr[i])/thermalKappa(tp, in, i);
                out.refValue[i] = 293.15;
            }
            break;
        }
        case ThermalPatchKind::externalFlux:
        {
            // :339-349
            const std::vector<scalar> qr = thermalEwhfQr(tp, in);
            for (std::size_t i = 0; i < n; ++i)
            {
                out.refGrad[i] = (tp.q[i] + qr[i])/thermalKappa(tp, in, i);
                out.refValue[i] = 293.15;
            }
            break;
        }
        case ThermalPatchKind::externalCoefficient:
        {
            // :350-452
            const std::vector<scalar> qr = thermalEwhfQr(tp, in);
            static const bool skipLayers = std::getenv("BRAE_CONTROL_THERMAL_NO_LAYERS") != nullptr;
            static const bool noRadiation = std::getenv("BRAE_CONTROL_THERMAL_NO_RADIATION") != nullptr;
            const scalar totalSolidRes = skipLayers ? scalar(0) : tp.totalSolidRes;
            const scalar emissivity = noRadiation ? scalar(0) : tp.emissivity;
            const scalar Ta = tp.Ta;
            for (std::size_t i = 0; i < n; ++i)
            {
                const scalar htc = tp.h[i] + VSMALL;
                const scalar Tp = in.Tb[i];
                scalar hrad = 0;
                if (emissivity > 0)
                {
                    const scalar eSig = emissivity*stefanBoltzmannOpenFOAM();
                    if (totalSolidRes > 0)
                    {
                        // :383-417: the layers' outer surface temperature iterated to 1 %
                        const scalar TpLambda = htc/(htc + 1/totalSolidRes);
                        const scalar Ts = TpLambda*Ta + (1 - TpLambda)*Tp;
                        const scalar hradTmp0 = eSig*((thermalPow3(Ta) + thermalPow3(Ts)) + Ta*Ts*(Ta + Ts));
                        scalar TaLambda = (htc + hradTmp0)/(htc + hradTmp0 + 1/totalSolidRes);
                        scalar TsiNew = TaLambda*Ta + (1 - TaLambda)*Tp;
                        scalar Tsi = Ts;
                        while (std::fabs(Tsi - TsiNew)/Tsi > 0.01)
                        {
                            Tsi = TsiNew;
                            const scalar hradNew = eSig*((thermalPow3(Ta) + thermalPow3(Tsi)) + Ta*Tsi*(Ta + Tsi));
                            TaLambda = (htc + hradNew)/(htc + hradNew + 1/totalSolidRes);
                            TsiNew = TaLambda*Ta + (1 - TaLambda)*Tp;
                        }
                        hrad = eSig*((thermalPow3(Ta) + thermalPow3(Tsi)) + Ta*Tsi*(Ta + Tsi));
                    }
                    else
                    {
                        hrad = eSig*((thermalPow3(Ta) + thermalPow3(Tp)) + Ta*Tp*(Ta + Tp));
                    }
                }
                const scalar hp = 1/(1/(htc + hrad) + totalSolidRes);
                const scalar hpTa = hp*Ta;
                const scalar kappaDeltaCoeffs = thermalKappa(tp, in, i)*in.deltaCoeffs[i];
                // :432-446: a flux out of the wall (qr < 0) joins hp as a coefficient, hp - qr/Tp; a flux into it the
                // reference temperature
                if (qr[i] < 0)
                {
                    const scalar hpmqr = hp - qr[i]/Tp;
                    out.refValue[i] = hpTa/hpmqr;
                    out.valueFraction[i] = hpmqr/(hpmqr + kappaDeltaCoeffs);
                }
                else
                {
                    out.refValue[i] = (hpTa + qr[i])/hp;
                    out.valueFraction[i] = hp/(hp + kappaDeltaCoeffs);
                }
            }
            break;
        }
        case ThermalPatchKind::lumpedMass:
        {
            // :153-212: once a time index, Q = gSum(kappa snGrad() magSf) with snGrad() the mixed one at valueFraction 1,
            // (refValue - patchInternalField) deltaCoeffs, refValue the wall temperature
            if (tp.timeIndex != in.timeIndex)
            {
                scalar Q = 0;
                for (std::size_t i = 0; i < n; ++i)
                {
                    const scalar snGrad = (tp.Tp[i] - in.Tc[i])*in.deltaCoeffs[i];
                    const scalar q = thermalKappa(tp, in, i)*snGrad;
                    Q += q*in.magSf[i];
                }
                const scalar dTp = -(Q/tp.mass/tp.Cp)*in.deltaT;
                for (std::size_t i = 0; i < n; ++i)
                {
                    tp.Tp[i] += dTp;
                }
                tp.timeIndex = in.timeIndex;
            }
            for (std::size_t i = 0; i < n; ++i)
            {
                out.refValue[i] = tp.Tp[i];
                out.valueFraction[i] = 1;
            }
            break;
        }
        case ThermalPatchKind::smoluchowski:
        {
            // smoluchowskiJumpTFvPatchScalarField.C:155-196: C2 = mu/rho*sqrt(psi*piByTwo)*2*gamma/Pr/(gamma + 1)*(2 - a)/a, left to right (field operators,
            // one rounding each); valueFraction 1/(1 + deltaCoeffs C2), refValue Twall, refGrad 0. aCoeff and KEbyRho
            // (:186-187) are computed and never read. CONTROL BRAE_CONTROL_THERMAL_SMOLUCHOWSKI_NO_JUMP=1: valueFraction 1,
            // the wall at Twall
            static const bool noJump = std::getenv("BRAE_CONTROL_THERMAL_SMOLUCHOWSKI_NO_JUMP") != nullptr;
            const scalar piByTwo = 0.5*M_PI;   // constant::mathematical::piByTwo = 0.5*pi (mathematicalConstants.H)
            const scalar a = tp.accommodationCoeff;
            const scalar g = tp.gamma;
            for (std::size_t i = 0; i < n; ++i)
            {
                scalar C2 = in.muB[i]/in.rhoB[i];
                C2 = C2*std::sqrt(in.psi[i]*piByTwo);
                C2 = C2*2.0;
                C2 = C2*g;
                C2 = C2/in.Pr;
                C2 = C2/(g + 1.0);
                C2 = C2*(2.0 - a);
                C2 = C2/a;
                out.valueFraction[i] = noJump ? scalar(1) : 1.0/(1.0 + in.deltaCoeffs[i]*C2);
                out.refValue[i] = tp.Twall[i];
            }
            break;
        }
        case ThermalPatchKind::totalFlowRate:
        {
            // :160-175
            for (std::size_t i = 0; i < n; ++i)
            {
                out.refValue[i] = tp.massFluxFraction;
                out.valueFraction[i] =
                    1.0/(1.0 + in.alphaEff[i]*in.deltaCoeffs[i]*in.magSf[i]/std::max(std::fabs(in.phi[i]), SMALL));
            }
            break;
        }
        case ThermalPatchKind::totalTemperature:
        case ThermalPatchKind::inletOutletTotalTemperature:
        {
            // totalTemperatureFvPatchScalarField.C:162-167, inletOutletTotalTemperatureFvPatchScalarField.C:175-178
            const scalar gM1ByG = (tp.gamma - 1.0)/tp.gamma;
            for (std::size_t i = 0; i < n; ++i)
            {
                const scalar negPhi = in.phi[i] < 0 ? scalar(1) : scalar(0);
                const scalar magSqrU = in.Ux[i]*in.Ux[i] + in.Uy[i]*in.Uy[i] + in.Uz[i]*in.Uz[i];
                out.refValue[i] = tp.T0[i]/(1.0 + 0.5*in.psi[i]*gM1ByG*negPhi*magSqrU);
                out.valueFraction[i] = tp.kind == ThermalPatchKind::totalTemperature ? scalar(1) : negPhi;
            }
            break;
        }
        case ThermalPatchKind::coupledBaffle:
        {
            // turbulentTemperatureCoupledBaffleMixedFvPatchScalarField.C:322-374: myKDelta = kappa(Tp) deltaCoeffs, the
            // neighbour's KDelta its own layered kappa times its deltaCoeffs, both mapped; refValue the neighbour's cells,
            // refGrad 0. CONTROL BRAE_CONTROL_THERMAL_NO_LAYERS=1: the layers dropped on both sides
            static const bool skipLayers = std::getenv("BRAE_CONTROL_THERMAL_NO_LAYERS") != nullptr;
            const std::vector<scalar> none;
            const std::vector<scalar>& tl = skipLayers ? none : tp.thicknessLayers;
            const std::vector<scalar>& tlN = skipLayers ? none : in.nbr->thicknessLayers;
            for (std::size_t i = 0; i < n; ++i)
            {
                const scalar kappaTp = thermalKappaLayered(thermalKappa(tp, in, i), in.deltaCoeffs[i], tl,
                                                           tp.kappaLayers);
                const scalar myKDelta = kappaTp*in.deltaCoeffs[i];
                const scalar kNbr = thermalKappaLayered(thermalKappaNbr(tp, in, i), in.deltaCoeffsNbr[i], tlN,
                                                        in.nbr->kappaLayers);
                const scalar nbrKDelta = kNbr*in.deltaCoeffsNbr[i];
                out.refValue[i] = in.TcNbr[i];
                out.refGrad[i] = 0;
                out.valueFraction[i] = nbrKDelta/(nbrKDelta + myKDelta);
            }
            break;
        }
        case ThermalPatchKind::radCoupled:
        {
            // turbulentTemperatureRadCoupledMixedFvPatchScalarField.C:467-651, thermalInertia off:
            // KDeltaC GREAT without layers, else 1/(sum thickness/kappa + SMALL); alpha = kappaTp (1 + KDeltaNbr/KDeltaC)
            // deltaCoeffs; valueFraction KDeltaNbr/(KDeltaNbr + alpha), refValue the neighbour's cells, refGrad
            // (qr + qrNbr)/kappaTp. CONTROL BRAE_CONTROL_THERMAL_NO_LAYERS=1: KDeltaC GREAT
            static const bool skipLayers = std::getenv("BRAE_CONTROL_THERMAL_NO_LAYERS") != nullptr;
            // qr on this patch and qrNbr, the neighbour's mapped (:538-559), in refGrad on both branches (:643, :650)
            const std::vector<scalar> qr = thermalQr(tp, in, false);
            const std::vector<scalar> qrNbr = thermalQr(tp, in, true);
            const scalar GREAT = 1.0e+15;
            scalar KDeltaC = GREAT;
            if (!tp.thicknessLayers.empty() && !skipLayers)
            {
                KDeltaC = 0.0;
                for (std::size_t l = 0; l < tp.thicknessLayers.size(); ++l)
                {
                    KDeltaC += tp.thicknessLayers[l]/tp.kappaLayers[l];
                }
                KDeltaC = 1.0/(KDeltaC + SMALL);
            }
            // thermalInertia (:569-644): the wall's heat capacity on both sides, mCpDt = Cp(p_b, Tp) rho_b/deltaCoeffs/dt
            // here and the neighbour's mapped, both pulling the face towards T's old-time value; the layers are not read.
            // CONTROL BRAE_CONTROL_THERMAL_INERTIA_OFF=1: the coefficients without it, the explicit form above (unit VFUT)
            static const bool inertiaOff = std::getenv("BRAE_CONTROL_THERMAL_INERTIA_OFF") != nullptr;
            if (tp.thermalInertia && !inertiaOff)
            {
                if (!in.TpOld || !in.CpB || !in.rhoThermoB || !in.CpNbr || !in.rhoThermoNbr)
                {
                    throw std::runtime_error("brae: T patch '" + tp.name + "' (" + tp.type + "): thermalInertia reached "
                                             "the update without T's old-time values or the thermo's Cp and rho on both "
                                             "sides.");
                }
                const scalar dt = in.deltaT;
                for (std::size_t i = 0; i < n; ++i)
                {
                    const scalar kappaTp = thermalKappa(tp, in, i);
                    const scalar KDelta = kappaTp*in.deltaCoeffs[i];
                    const scalar KDeltaNbr = thermalKappaNbr(tp, in, i)*in.deltaCoeffsNbr[i];
                    const scalar mCpDtNbr = in.CpNbr[i]*in.rhoThermoNbr[i]/in.deltaCoeffsNbr[i]/dt;
                    const scalar mCpDt = in.CpB[i]*in.rhoThermoB[i]/in.deltaCoeffs[i]/dt;
                    const scalar alpha = KDeltaNbr + mCpDt + mCpDtNbr;
                    out.valueFraction[i] = alpha/(alpha + KDelta);
                    const scalar c = KDeltaNbr*in.TcNbr[i] + (mCpDt + mCpDtNbr)*in.TpOld[i];
                    out.refValue[i] = c/alpha;
                    out.refGrad[i] = (qr[i] + qrNbr[i])/kappaTp;
                }
                break;
            }
            for (std::size_t i = 0; i < n; ++i)
            {
                const scalar kappaTp = thermalKappa(tp, in, i);
                const scalar KDeltaNbr = thermalKappaNbr(tp, in, i)*in.deltaCoeffsNbr[i];
                const scalar alpha = kappaTp*(1 + KDeltaNbr/KDeltaC)*in.deltaCoeffs[i];
                out.valueFraction[i] = KDeltaNbr/(KDeltaNbr + alpha);
                out.refValue[i] = in.TcNbr[i];
                out.refGrad[i] = (qr[i] + qrNbr[i])/kappaTp;
            }
            break;
        }
        case ThermalPatchKind::humidityCoupled:
        {
            // humidityTemperatureCoupledMixedFvPatchScalarField.C:446-730, neither side a fluid (no mode): mpCpdt and dmHfg
            // are the neighbour's and this side's zeros (:695-705). myKDelta = K deltaCoeffs, harmonic
            // with this side's layers only; alpha = KDeltaNbr + mpCpdt - (qr + qrNbr)/Tp; refGrad stays the constructor's
            // 0. TpOld enters only times mpCpdt. CONTROL BRAE_CONTROL_THERMAL_NO_LAYERS=1: the layers dropped
            static const bool skipLayers = std::getenv("BRAE_CONTROL_THERMAL_NO_LAYERS") != nullptr;
            const scalar mpCpdt = scalar(0) + scalar(0);
            const scalar dmHfg = scalar(0) + scalar(0);
            // qr on this patch and qrNbr, the neighbour's mapped (:707-719)
            const std::vector<scalar> qr = thermalQr(tp, in, false);
            const std::vector<scalar> qrNbr = thermalQr(tp, in, true);
            for (std::size_t i = 0; i < n; ++i)
            {
                const scalar K = thermalKappa(tp, in, i);
                const scalar KDeltaNbr = thermalKappaNbr(tp, in, i)*in.deltaCoeffsNbr[i];
                scalar myKDelta = K*in.deltaCoeffs[i];
                if (!tp.thicknessLayers.empty() && !skipLayers)
                {
                    myKDelta = 1.0/myKDelta;
                    for (std::size_t l = 0; l < tp.thicknessLayers.size(); ++l)
                    {
                        myKDelta += tp.thicknessLayers[l]/tp.kappaLayers[l];
                    }
                    myKDelta = 1.0/myKDelta;
                }
                const scalar Tp = in.Tb[i];
                const scalar TpOld = in.Tb[i];
                const scalar alpha = KDeltaNbr + mpCpdt - (qr[i] + qrNbr[i])/Tp;
                out.valueFraction[i] = alpha/(alpha + myKDelta);
                out.refValue[i] = (KDeltaNbr*in.TcNbr[i] + mpCpdt*TpOld + dmHfg)/alpha;
                out.refGrad[i] = 0;
            }
            break;
        }
        case ThermalPatchKind::baffle1D:
        {
            // thermalBaffle1DFvPatchScalarField.C:356-396: myKDelta = deltaCoeffs kappaEff, the neighbour's T on
            // its patch as it stands (its evaluate this assembly where it comes first, :378-380), the solid's kappa at
            // the walls' mean, KDeltaSolid = kappas/thickness; valueFraction alpha/(alpha + myKDelta), refValue
            // (KDeltaSolid nbrTp + qs/2)/alpha, alpha = KDeltaSolid - qr/Tp. refGrad stays the constructor's 0
            //
            // baffleActivated off: updateCoeffs skips all of that (:345, `if (baffleActivated_)`), and the patch stays
            // at the constructor's refValue (the value entry), refGrad 0, valueFraction 0 (:126-135): T on the plate is
            // its face cells', the plate adiabatic. CONTROL BRAE_CONTROL_THERMAL_BAFFLE_ALWAYS_ACTIVE=1: the switch
            // ignored, the baffle run active
            static const bool alwaysActive = std::getenv("BRAE_CONTROL_THERMAL_BAFFLE_ALWAYS_ACTIVE") != nullptr;
            if (!tp.baffleActivated && !alwaysActive)
            {
                out.refValue = tp.constructedRefValue;
                break;
            }
            // CONTROL BRAE_CONTROL_THERMAL_BAFFLE_NO_QS=1: the solid's heat source qs left out of refValue (unit VTP)
            static const bool noQs = std::getenv("BRAE_CONTROL_THERMAL_BAFFLE_NO_QS") != nullptr;
            // qr (:366-374): qrRelaxation qr_b + (1 - qrRelaxation) qrPrevious, in that order, which becomes qrPrevious;
            // only while the baffle is active
            std::vector<scalar> qr = thermalQr(tp, in, false);
            if (tp.qrName != "none")
            {
                for (std::size_t i = 0; i < n; ++i)
                {
                    qr[i] = tp.qrRelaxation*qr[i] + (1.0 - tp.qrRelaxation)*tp.qrPrevious[i];
                }
                tp.qrPrevious = qr;
            }
            for (std::size_t i = 0; i < n; ++i)
            {
                const scalar kappaw = thermalKappa(tp, in, i);
                const scalar Tp = in.Tb[i];
                const scalar myKDelta = in.deltaCoeffs[i]*kappaw;
                const scalar nbrTp = in.TbNbr[i];
                const scalar Tm = (Tp + nbrTp)/2.0;
                const scalar kappas = tp.solidPower ? tp.solidKappa*std::pow(Tm/tp.solidTref, tp.solidN0) : tp.solidKappa;
                const scalar KDeltaSolid = kappas/tp.thickness[i];
                const scalar alpha = KDeltaSolid - qr[i]/Tp;
                out.valueFraction[i] = alpha/(alpha + myKDelta);
                out.refValue[i] = (KDeltaSolid*nbrTp + (noQs ? scalar(0) : tp.qs[i])/2.0)/alpha;
                out.refGrad[i] = 0;
            }
            break;
        }
    }
    // externalWallHeatFluxTemperature: valueFraction and refValue lerped from the last update's by relaxation
    // (:455-456, lerp Scalar.H:326-329), in every mode; the result is the next update's state. CONTROL
    // BRAE_CONTROL_THERMAL_NO_RELAXATION=1: relaxation taken as 1, the last update's coefficients ignored
    const bool ewhf = tp.kind == ThermalPatchKind::externalPower
                   || tp.kind == ThermalPatchKind::externalFlux
                   || tp.kind == ThermalPatchKind::externalCoefficient;
    if (ewhf)
    {
        static const bool noRelaxation = std::getenv("BRAE_CONTROL_THERMAL_NO_RELAXATION") != nullptr;
        const scalar t = noRelaxation ? scalar(1) : tp.relaxation;
        for (std::size_t i = 0; i < n; ++i)
        {
            out.valueFraction[i] = (scalar(1) - t)*tp.mixedValueFraction[i] + t*out.valueFraction[i];
            out.refValue[i] = (scalar(1) - t)*tp.mixedRefValue[i] + t*out.refValue[i];
        }
        tp.mixedRefValue = out.refValue;
        tp.mixedRefGrad = out.refGrad;
        tp.mixedValueFraction = out.valueFraction;
    }
}

// mixedFvPatchField::evaluate (mixedFvPatchField.C:231-247): lerp(patchInternalField + refGrad/deltaCoeffs, refValue,
// valueFraction), lerp(a, b, t) = (1 - t) a + t b (Scalar.H:326-329). The T a later patch of the same assembly reads
// from this one (thermalBaffle1D's nbrTp)
inline std::vector<scalar> thermalEvaluate(
    const ThermalPatchCoeffs& c,
    const ThermalPatchInputs& in,
    std::size_t n)
{
    std::vector<scalar> v(n);
    for (std::size_t i = 0; i < n; ++i)
    {
        const scalar a = in.Tc[i] + c.refGrad[i]/in.deltaCoeffs[i];
        v[i] = (scalar(1) - c.valueFraction[i])*a + c.valueFraction[i]*c.refValue[i];
    }
    return v;
}

} // namespace brae
