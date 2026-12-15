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
// The driver hands in what OpenFOAM's updateCoeffs reads at the point it runs (ThermalPatchInputs) and applies the
// coefficients in its own energy boundary. readThermalPatch reads each condition's own entry again from the field file
// (the shared reader keeps no slot for them) and refuses by name what is not carried.
#include "fv_patch_field.cuh"
#include "foam_dict.cuh"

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
    inletOutletTotalTemperature
};

// what temperatureCoupledBase::kappa(Tp) returns (temperatureCoupledBase.C:258-416): the turbulence model's kappaEff for
// fluidThermo (:268-282), the kappaValue PatchFunction1 for function (:397-402)
enum class ThermalKappaMethod : int
{
    fluidThermo,
    function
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
    std::vector<scalar> Tinf;            // wallHeatTransfer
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
// and function are carried. solidThermo and directionalSolidThermo look up a solidThermo and lookup a kappa field in the
// registry (:328-389), neither of which rhoSimpleFoam or rhoCentralFoam has: OpenFOAM stops at the first update there, and
// brae refuses the method by name at the start.
inline void readThermalKappa(
    ThermalPatch& tp,
    const FoamDict& e,
    const std::string& who)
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
        tp.kappaValue = thermalFieldEntry(e, "kappaValue", tp.nFaces, who, true);
        // alphaValue is required too (:177-182), though kappa() does not read it
        (void)thermalFieldEntry(e, "alphaValue", tp.nFaces, who, true);
        return;
    }
    if (method == "solidThermo" || method == "directionalSolidThermo" || method == "lookup")
    {
        throw std::runtime_error(who + "kappaMethod " + method + " takes kappa from " +
                                 (method == "lookup" ? std::string("a field named by `kappa` in the registry")
                                                     : std::string("a solidThermo"))
                                 + " (temperatureCoupledBase.C:328-389), which this solver does not have (OpenFOAM stops "
                                 "at the first update); brae carries fluidThermo and function.");
    }
    throw std::runtime_error(who + "kappaMethod `" + method + "` is not one of fluidThermo, solidThermo, "
                             "directionalSolidThermo, lookup, function (temperatureCoupledBase.C:42-49).");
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
    // radiation: these solvers carry no radiation model, so no qr field exists, and OpenFOAM's lookupPatchField of it stops
    // the run (externalWallHeatFluxTemperatureFvPatchScalarField.C:313-322)
    const std::string qr = thermalWordOr(e, "qr", "none");
    if (qr != "none")
    {
        throw std::runtime_error(who + "it adds the radiative flux `" + qr + "` (qr), which no radiation model of this "
                                 "solver provides (OpenFOAM stops looking it up); brae carries qr none.");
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
        const std::string mode = thermalWordOr(e, "mode", "");
        // relaxation lerps the coefficients from the last update's (:455-456), state brae does not carry
        const scalar relaxation = thermalScalarOr(e, "relaxation", 1, who);
        if (relaxation != scalar(1))
        {
            throw std::runtime_error(who + "relaxation " + std::to_string(relaxation) + " blends each update's "
                                     "coefficients with the last update's (externalWallHeatFluxTemperatureFvPatchScalar"
                                     "Field.C:455-456), which brae does not carry; it carries relaxation 1.");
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

// kappa(Tp) per face (temperatureCoupledBase.C:258-416)
inline scalar thermalKappa(
    const ThermalPatch& tp,
    const ThermalPatchInputs& in,
    std::size_t i)
{
    if (tp.kappaMethod == ThermalKappaMethod::function)
    {
        return tp.kappaValue[i];
    }
    return in.Cp*(in.alphaEff[i]/in.CpByCpv);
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
        case ThermalPatchKind::externalPower:
        {
            // :326-338: refGrad (Q/gSum(magSf) + qr)/kappa, refValue 293.15 "prevents FPE", valueFraction 0
            scalar area = 0;
            for (std::size_t i = 0; i < n; ++i)
            {
                area += in.magSf[i];
            }
            for (std::size_t i = 0; i < n; ++i)
            {
                out.refGrad[i] = (tp.Q/area + scalar(0))/thermalKappa(tp, in, i);
                out.refValue[i] = 293.15;
            }
            break;
        }
        case ThermalPatchKind::externalFlux:
        {
            // :339-349
            for (std::size_t i = 0; i < n; ++i)
            {
                out.refGrad[i] = (tp.q[i] + scalar(0))/thermalKappa(tp, in, i);
                out.refValue[i] = 293.15;
            }
            break;
        }
        case ThermalPatchKind::externalCoefficient:
        {
            // :350-452, qr 0 (the `qr >= 0` branch)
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
                out.refValue[i] = (hpTa + scalar(0))/hp;
                out.valueFraction[i] = hp/(hp + kappaDeltaCoeffs);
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
    }
}

} // namespace brae
