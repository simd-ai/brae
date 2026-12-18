#pragma once
// radiation_properties.cuh -- what OpenFOAM v2412's `radiation` fvOption reads when rhoSimpleFoam builds it, and what
// the P1 model's boundary conditions read after it, with everything brae does not port refused by name.
//
// provenance:
//   openfoam:
//     src/thermophysicalModels/radiation/fvOptions/radiation/radiation.C:48-65   the option: fields = (he), the model
//                                                                                 from thermo.T()
//     src/thermophysicalModels/radiation/radiationModels/radiationModel/radiationModelNew.C:34-84
//                                     constant/radiationProperties (absent: model `none`), `radiationModel`
//     .../radiationModel/radiationModel.C:86-110, :141-165                       `radiation` (default on), `solverFreq`
//                                     (default 1, max(1, .)), the three sub-models
//     .../radiationModels/P1/P1.C:53-120                                         G MUST_READ, qr READ_IF_PRESENT
//     .../submodels/absorptionEmissionModel/constantAbsorptionEmission/constantAbsorptionEmission.C:51-62
//     .../submodels/scatterModel/{noScatter,constantScatter}                   sigmaEff 0, sigma (3 - C)
//     .../submodels/boundaryRadiationProperties/boundaryRadiationProperties.C:44-178, lookup/lookup.C:64-88
//   brae:
//     reference: radiationP1_cpp.{cuh,cu}
//
// OPENFOAM BUILDS THE SUB-MODELS ONLY WHEN ASKED. radiationModel::initialise (radiationModel.C:86-110) creates the
// absorption/emission, scatter and soot sub-models only when their keyword is present and only when `radiation` is on;
// P1::calculate then dereferences absorptionEmission_ and scatter_ (P1.C:210-213) and P1::Rp dereferences
// absorptionEmission_ from the energy source (P1.C:250-258). So a P1 case without `absorptionEmissionModel` or
// `scatterModel`, or with `radiation off`, stops OpenFOAM at its first energy equation with `unallocated autoPtr of type
// ...absorptionEmissionModel` (or ...scatterModel), autoPtrI.H:125 -- MEASURED, serial v2412 on the P1 fixture of
// tests/radiation/p1_case.py, one run each. Each is refused here by name: a run OpenFOAM cannot make has no answer to
// agree with.
#include "foam_dict.cuh"
#include "thermal_patch_fields.cuh"   // stefanBoltzmannOpenFOAM: physicoChemical::sigma in OpenFOAM's operation order

#include <fstream>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace brae {
namespace radiation {

// The model's dictionary, as P1 runs it. Absent file: the option selects `none` (radiationModelNew.C:54-68).
struct RadiationProperties
{
    // "P1" or "none". Every other radiationModel is refused by name at read.
    std::string model = "none";
    // solverFreq: calculate() runs at the first call and wherever timeIndex % solverFreq == 0 (radiationModel.C:234-238)
    label       solverFreq = 1;
    // constantAbsorptionEmission's three constants (the band-0 continuous phase; aDisp, eDisp, EDisp are zero in the base,
    // absorptionEmissionModel.C:62-158)
    scalar      absorptivity = 0;
    scalar      emissivity = 0;
    scalar      E = 0;
    // constantScatter's sigma and C; none: sigmaEff = 0 (noScatter.C)
    bool        constantScatter = false;
    scalar      scatterSigma = 0;
    scalar      scatterC = 0;
    // the file it was read from, for the refusals of the conditions that need it
    std::string source;
};

// physicoChemical::sigma, the Stefan-Boltzmann constant, as OpenFOAM forms it (physicoChemicalConstants.C:72-89)
inline scalar stefanBoltzmann()
{
    return stefanBoltzmannOpenFOAM();
}

// A dimensioned entry read as dimensioned<scalar>(name, dict) reads it: an optional name, optional `[...]` exponents, the
// value (dimensionedType.C:240-252, checkDims false). Returns the value and the seven exponents it carried; `hadDims`
// false when the entry wrote none, which makes it dimensionless.
struct DimensionedEntry
{
    scalar              value = 0;
    std::vector<scalar> dims;
    bool                hadDims = false;
};

inline DimensionedEntry readDimensionedEntry(
    const FoamDict& d,
    const std::string& key,
    const std::string& who)
{
    const std::vector<std::string>* t = d.find(key);
    if (!t || t->empty())
    {
        throw std::runtime_error(who + "entry '" + key + "' is missing; OpenFOAM reads it MUST_READ.");
    }
    std::string joined;
    for (const std::string& s : *t)
    {
        joined += " " + s;
    }
    static const std::regex form(
        R"(^\s*(?:([A-Za-z_][A-Za-z0-9_]*)\s+)?(?:\[([^\]]*)\]\s*)?([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)\s*$)");
    std::smatch m;
    if (!std::regex_match(joined, m, form))
    {
        throw std::runtime_error(who + "entry '" + key + "' is `" + joined + "`; brae reads `[name] [exponents] value`, the "
                                 "form dimensioned<scalar> reads, with the dimensions as numeric exponents.");
    }
    DimensionedEntry out;
    out.value = std::stod(m[3].str());
    if (m[2].matched)
    {
        out.hadDims = true;
        std::istringstream is(m[2].str());
        std::string w;
        while (is >> w)
        {
            try
            {
                std::size_t used = 0;
                out.dims.push_back(std::stod(w, &used));
                if (used != w.size())
                {
                    throw std::invalid_argument(w);
                }
            }
            catch (const std::exception&)
            {
                throw std::runtime_error(who + "entry '" + key + "' writes its dimensions as `[" + m[2].str() + "]`; brae "
                                         "reads numeric exponents only (a unit name carries a multiplier OpenFOAM applies "
                                         "to the value, dimensionSetIO.C).");
            }
        }
        if (out.dims.size() != 5 && out.dims.size() != 7)
        {
            throw std::runtime_error(who + "entry '" + key + "' has " + std::to_string(out.dims.size()) + " dimension "
                                     "exponents; OpenFOAM reads five or seven.");
        }
        out.dims.resize(7, scalar(0));
    }
    return out;
}

// The dimensions OpenFOAM checks. constantAbsorptionEmission reads its constants with whatever dimensions they carry
// (dimensioned(name, dict), checkDims false, constantAbsorptionEmission.C:58-61), and absorptionEmissionModel::a(), e(), E()
// add each to the base model's zero dispersed-phase field of dimless/dimLength, or of dimMass/dimLength/pow3(dimTime) for
// E (absorptionEmissionModel.C:63-92, :95-158): the sum checks them, so a constant written without them, or with others,
// stops OpenFOAM at P1's first calculate().
inline void requireDimensions(
    const DimensionedEntry& e,
    const std::vector<scalar>& want,
    const std::string& key,
    const std::string& who)
{
    bool same = e.hadDims;
    if (same)
    {
        for (std::size_t i = 0; i < 7; ++i)
        {
            if (e.dims[i] != want[i])
            {
                same = false;
            }
        }
    }
    if (!same)
    {
        std::string w;
        for (const scalar x : want)
        {
            w += (w.empty() ? "" : " ") + std::to_string(static_cast<int>(x));
        }
        throw std::runtime_error(who + "entry '" + key + "' does not carry the dimensions [" + w + "] of the field "
                                 "absorptionEmissionModel adds it to (absorptionEmissionModel.C:63-158); OpenFOAM stops at "
                                 "that sum (`Different dimensions for +`). Refused: a run OpenFOAM cannot make has no "
                                 "answer to agree with.");
    }
}

// constant/radiationProperties, read as the fvOption's model reads it. `fvOptionActive` false: no radiation fvOption, or
// an inactive one -- nothing is read and the model is none.
inline RadiationProperties readRadiationProperties(
    const std::string& caseDir,
    bool fvOptionActive)
{
    RadiationProperties rp;
    if (!fvOptionActive)
    {
        return rp;
    }
    const std::string path = caseDir + "/constant/radiationProperties";
    rp.source = path;
    {
        std::ifstream f(path.c_str());
        if (!f.good())
        {
            // radiationModelNew.C:54-68: "Radiation model not active: radiationProperties not found", model none, whose
            // Sh is zero (noRadiation)
            rp.model = "none";
            return rp;
        }
    }
    const std::string who = "brae: " + path + ": ";
    const FoamDict d = readDict(path);
    if (!d.found("radiationModel"))
    {
        throw std::runtime_error(who + "no `radiationModel`; OpenFOAM reads it MUST_READ (radiationModelNew.C:60).");
    }
    rp.model = d.wordOr("radiationModel", "");
    if (rp.model == "none")
    {
        return rp;
    }
    if (rp.model != "P1")
    {
        throw std::runtime_error(
            who + "radiationModel `" + rp.model + "`: brae ports P1 only (src/thermophysicalModels/radiation/radiationModels/"
            "P1); fvDOM, viewFactor, solarLoad and opaqueSolid are not ported. Refused rather than run without radiation.");
    }
    // `radiation off` leaves the sub-models unbuilt (radiationModel.C:88) and P1::Rp dereferences the null absorption
    // model from the energy source (P1.C:256): OpenFOAM stops at the first EEqn
    if (!d.switchOr("radiation", true))
    {
        throw std::runtime_error(
            who + "`radiation off` with radiationModel P1: OpenFOAM builds no absorption model then (radiationModel.C:"
            "88-109) and P1::Rp dereferences it from the energy source (P1.C:250-258), so the run stops at the first "
            "energy equation (`unallocated autoPtr of type ...absorptionEmissionModel`). Refused.");
    }
    {
        const std::vector<std::string>* sf = d.find("solverFreq");
        if (sf && !sf->empty())
        {
            rp.solverFreq = static_cast<label>(std::max(1, d.intOr("solverFreq", 1)));
        }
    }
    // absorption/emission
    if (!d.found("absorptionEmissionModel"))
    {
        throw std::runtime_error(
            who + "no `absorptionEmissionModel`: OpenFOAM leaves the model unallocated (radiationModel.C:92-98) and "
            "P1::calculate dereferences it (P1.C:210), stopping the run (`unallocated autoPtr`). Refused.");
    }
    const std::string aem = d.wordOr("absorptionEmissionModel", "");
    if (aem != "constantAbsorptionEmission")
    {
        throw std::runtime_error(
            who + "absorptionEmissionModel `" + aem + "`: brae ports constantAbsorptionEmission only (src/thermophysical"
            "Models/radiation/submodels/absorptionEmissionModel/constantAbsorptionEmission); greyMean and the band and "
            "species models read a reacting mixture rhoSimpleFoam's pureMixture does not have, and none leaves P1 with a "
            "zero absorption. Refused rather than run with another absorption.");
    }
    {
        // dict.optionalSubDict(typeName + "Coeffs") (constantAbsorptionEmission.C:58)
        const FoamDict* c = d.optionalSubDict("constantAbsorptionEmissionCoeffs");
        const std::string cw = who + "constantAbsorptionEmissionCoeffs: ";
        const DimensionedEntry a = readDimensionedEntry(*c, "absorptivity", cw);
        const DimensionedEntry e = readDimensionedEntry(*c, "emissivity", cw);
        const DimensionedEntry E = readDimensionedEntry(*c, "E", cw);
        const std::vector<scalar> perLength = {0, -1, 0, 0, 0, 0, 0};
        const std::vector<scalar> power = {1, -1, -3, 0, 0, 0, 0};
        requireDimensions(a, perLength, "absorptivity", cw);
        requireDimensions(e, perLength, "emissivity", cw);
        requireDimensions(E, power, "E", cw);
        rp.absorptivity = a.value;
        rp.emissivity = e.value;
        rp.E = E.value;
    }
    // scatter
    if (!d.found("scatterModel"))
    {
        throw std::runtime_error(
            who + "no `scatterModel`: OpenFOAM leaves the model unallocated (radiationModel.C:100-103) and P1::calculate "
            "dereferences it (P1.C:213), stopping the run (`unallocated autoPtr`). Refused.");
    }
    const std::string sm = d.wordOr("scatterModel", "");
    if (sm == "constantScatter")
    {
        // sigma_("sigma", dimless/dimLength, coeffsDict_), C_("C", dimless, coeffsDict_) (constantScatter.C:51-62):
        // checkDims true, so the value alone is accepted and other dimensions are OpenFOAM's FatalIOError
        const FoamDict* c = d.optionalSubDict("constantScatterCoeffs");
        const std::string cw = who + "constantScatterCoeffs: ";
        const DimensionedEntry s = readDimensionedEntry(*c, "sigma", cw);
        const DimensionedEntry C = readDimensionedEntry(*c, "C", cw);
        if (s.hadDims)
        {
            requireDimensions(s, {0, -1, 0, 0, 0, 0, 0}, "sigma", cw);
        }
        if (C.hadDims)
        {
            requireDimensions(C, {0, 0, 0, 0, 0, 0, 0}, "C", cw);
        }
        rp.constantScatter = true;
        rp.scatterSigma = s.value;
        rp.scatterC = C.value;
    }
    else if (sm != "none")
    {
        throw std::runtime_error(
            who + "scatterModel `" + sm + "`: brae ports none and constantScatter (src/thermophysicalModels/radiation/"
            "submodels/scatterModel). Refused.");
    }
    // soot: absent or none is no model (radiationModel.C:105-108, :240-243); a soot model reads a reacting mixture
    if (d.found("sootModel"))
    {
        const std::string so = d.wordOr("sootModel", "");
        if (so != "none")
        {
            throw std::runtime_error(
                who + "sootModel `" + so + "`: brae ports none only; mixtureFractionSoot reads a reacting mixture "
                "rhoSimpleFoam's pureMixture does not have. Refused.");
        }
    }
    return rp;
}

// constant/boundaryRadiationProperties: per patch, the emissivity a Marshak condition reads
// (boundaryRadiationProperties::emissivity, boundaryRadiationProperties.C:183-209). The entry is matched by the patch's
// name, a regular expression allowed (findEntry(pp.name(), keyType::REGEX), :89-90), and its type is `lookup` (`mode`
// before 1812, boundaryRadiationPropertiesPatch.C:56), whose emissivity is a plain scalar (lookup.C:64-76). The other
// types -- opaqueDiffusive, opaqueReflective, transparent -- take their emissivity from a wall absorption model, a
// solidAbsorption one from the solid region on the other side of a mapped wall (multi-region); refused by name where a
// condition asks for them.
struct BoundaryRadiationProperties
{
    bool                     present = false;  // the file exists
    std::vector<bool>        set;              // per patch: an entry matched it
    std::vector<std::string> type;             // per patch: its type, empty when unmatched
    std::vector<scalar>      emissivity;       // per patch: lookup's emissivity
    std::vector<std::string> error;            // per patch: why its emissivity cannot be given
    std::string              source;
};

inline BoundaryRadiationProperties readBoundaryRadiationProperties(
    const std::string& caseDir,
    const std::vector<std::string>& patchNames)
{
    BoundaryRadiationProperties b;
    const std::size_t n = patchNames.size();
    b.set.assign(n, false);
    b.type.assign(n, "");
    b.emissivity.assign(n, scalar(0));
    b.error.assign(n, "");
    const std::string path = caseDir + "/constant/boundaryRadiationProperties";
    b.source = path;
    {
        std::ifstream f(path.c_str());
        if (!f.good())
        {
            return b;
        }
    }
    b.present = true;
    const FoamDict d = readDict(path);
    for (std::size_t pi = 0; pi < n; ++pi)
    {
        const FoamDict* e = d.subDict(patchNames[pi]);
        if (!e)
        {
            continue;
        }
        b.set[pi] = true;
        std::string t = e->wordOr("type", "");
        if (t.empty())
        {
            t = e->wordOr("mode", "");
        }
        b.type[pi] = t;
        const std::string who = "brae: " + path + ", patch '" + patchNames[pi] + "': ";
        if (t == "lookup")
        {
            const std::vector<std::string>* v = e->find("emissivity");
            if (!v || v->size() != 1)
            {
                b.error[pi] = who + "lookup's `emissivity` is read as one scalar (lookup.C:74, dict.get<scalar>); it is "
                              "missing or not one value.";
                continue;
            }
            try
            {
                std::size_t used = 0;
                b.emissivity[pi] = std::stod(v->front(), &used);
                if (used != v->front().size())
                {
                    throw std::invalid_argument(v->front());
                }
            }
            catch (const std::exception&)
            {
                b.error[pi] = who + "lookup's `emissivity` is `" + v->front() + "`, not a number.";
            }
        }
        else
        {
            b.error[pi] = who + "type `" + t + "`: brae ports the `lookup` emissivity only; opaqueDiffusive, "
                          "opaqueReflective and transparent take it from a wall absorption model (wallAbsorptionEmission"
                          "Model; solidAbsorption samples the solid region across a mapped wall, a multi-region case). "
                          "Refused.";
        }
    }
    return b;
}

// The emissivity a Marshak condition on patch pi reads, or OpenFOAM's FatalError for an unmatched patch
// (boundaryRadiationProperties.C:202-208) -- raised at the first update, as OpenFOAM raises it
inline scalar boundaryEmissivity(
    const BoundaryRadiationProperties& b,
    std::size_t pi,
    const std::string& patchName)
{
    if (!b.present || !b.set[pi])
    {
        throw std::runtime_error(
            "brae: patch '" + patchName + "' is not found in constant/boundaryRadiationProperties, which its Marshak "
            "condition on G reads the emissivity from; OpenFOAM stops there (`Patch : " + patchName + " is not found in "
            "the boundaryRadiationProperties. Please add it`, boundaryRadiationProperties.C:202-206).");
    }
    if (!b.error[pi].empty())
    {
        throw std::runtime_error(b.error[pi]);
    }
    return b.emissivity[pi];
}

} // namespace radiation
} // namespace brae
