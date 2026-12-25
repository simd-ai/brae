#pragma once
// refuseFrozenPerStepBC -- the guard for boundary conditions that need a PER-STEP driver update.
//
// The patch-field factory ACCEPTS fixedMean, fanPressure, codedFixedValue and codedMixed on the strength
// of a per-step update its own comment promises -- "the solver recomputes refValue every step" -- and
// only some drivers keep that promise: gpuPimpleFoam maintains all four (collectFixedMean /
// collectFanPressure / setupCodedBCs), gpuSimpleFoam and rhoSimpleFoam's default path the coded pair, and those
// three the expression pair, exprFixedValue and exprMixed (setupExprBCs). On every other driver the
// patch was built from the file `value` and never touched again: a frozen boundary where the case asked
// for a maintained mean, a fan curve, or a compiled snippet -- the unhonoured-contract pattern this tree
// keeps finding, with the refusal written (collectFixedMean's own message) but unreachable from the
// drivers that needed it. So those drivers call this at their READ sites -- the last place the
// dictionary type still exists -- and refuse by name.
#include "brae_notice.cuh"         // noticeEquivalent: refuseUseImplicit's inert fields
#include "foam_dict.cuh"            // isConstraintPatchType: refuseCalculatedT
#include "foam_field_reader.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace brae {

template<class T>
inline void refuseFrozenPerStepBC(
    const FieldData<T>&  fd,
    const std::string&   fieldName,
    const char*          driver,
    bool                 codedMaintained,
    // the pressure-driven velocity inlets (PressureFluxVelocityPatchField): kept where the driver hands U's patches
    // the flux at every update -- DeviceSimpleSolver::updatePressureFluxU on simpleFoam's, pimpleFoam's and
    // rhoSimpleFoam's default paths, pushFluxToPatches on interFoam's
    bool                 fluxVelocityMaintained = false,
    // fan and fanPressure on p: kept where the driver runs DeviceSimpleSolver's pressure corrector with their updates wired
    // (computeFanJump/applyFanJump for the fan's jump, setFanPressure for fanPressure's p0) -- gpuSimpleFoam's and
    // rhoSimpleFoam's
    bool                 fanMaintained = false,
    // fixedMean: kept where the driver updates the patch from its cells at the field's updateCoeffs -- DeviceSimpleSolver on
    // U (updateFixedMeanU) and on p (updateFixedMean) on simpleFoam's, pimpleFoam's and rhoSimpleFoam's default paths
    bool                 fixedMeanMaintained = false,
    // the mapped family on U (mapped, mappedField, mappedFlowRate, outletMappedUniformInlet; and, unit MAP2, mappedMixed,
    // mappedMixedField, the two internal-value types and mappedVelocityFlux) and the heat-addition inlet on T: kept where
    // the driver re-samples the patch at every updateCoeffs OpenFOAM runs -- DeviceSimpleSolver::updateMappedInlets,
    // updateOutletMappedU and the MAP2 updates on simpleFoam's, pimpleFoam's and rhoSimpleFoam's default paths, and the
    // family on U in interFoam's device loop (its U hook, InterMappedU)
    bool                 mappedMaintained = false,
    // advective and acousticWaveTransmissive on U: kept where the driver rebuilds refValue and valueFraction from the
    // old-time patch values at every updateCoeffs -- interFoam's device loop (its U hook, updateAdvectiveCoeffs);
    // gpuPimpleFoam's DeviceSimpleSolver::updateAdvective does it without passing through this guard
    bool                 advectiveMaintained = false,
    // the synthetic-turbulence inlets on U (turbulentDigitalFilterInlet, turbulentDFSEMInlet, turbulentInlet): kept where the
    // driver draws them once a time index at U's first updateCoeffs -- DeviceSimpleSolver::updateDfmInlets on pimpleFoam's
    // default path by its step's clock, and on simpleFoam's and rhoSimpleFoam's by the iteration's (setSteadyInletClock);
    // interFoam's two loops at UEqn's assembly (TurbulentInletDraws, turbulent_inlet_draws_cpp.cuh)
    bool                 turbulentInletMaintained = false)
{
    for (const auto& b : fd.boundary)
    {
        // their value is the flux's, n*phi/magSf or its kin, rebuilt at every updateCoeffs
        // (pressureInletVelocityFvPatchVectorField.C:105-137 and the others'); a driver that never hands the patch its
        // flux would hold the file `value` for the whole run
        const bool fluxVelocity =
            b.type == "pressureInletVelocity"
         || b.type == "pressureInletUniformVelocity"
         || b.type == "pressureDirectedInletVelocity"
         || b.type == "pressureDirectedInletOutletVelocity"
         || b.type == "pressureNormalInletOutletVelocity"
            // ...and swirlFlowRateInletVelocity, whose normal velocity is divided by rho_b at every updateCoeffs under a
            // mass flux (swirlFlowRateInletVelocityFvPatchVectorField.C:178-184): kept where the flux is volumetric, and
            // on rhoSimpleFoam's default path, which divides it (DeviceSimpleSolver::updateSwirlFlowRateMassU)
         || b.type == "swirlFlowRateInletVelocity"
            // ...and the flow-rate outlets and flowRateInletVelocity's extrapolated profile, whose value is the cells'
            // profile scaled to a rate at every updateCoeffs (ScaledProfileVelocityPatchField): kept where the driver
            // hands the patch its cells (DeviceSimpleSolver::updateScaledProfileU, interFoam's
            // updateScaledProfilePatches)
         || b.type == "flowRateOutletVelocity"
         || b.type == "matchedFlowRateOutletVelocity"
         || (b.type == "flowRateInletVelocity" && b.extrapolateProfile);
        if (fluxVelocity && !fluxVelocityMaintained)
        {
            throw std::runtime_error(
                std::string("brae: ") + driver + " builds " + fieldName + " patch '" + b.name + "' of type '" + b.type
                + "' and never hands it the flux, rho_b or its cells' velocity, where OpenFOAM recomputes it from "
                "them at every "
                "updateCoeffs. simpleFoam's, pimpleFoam's and rhoSimpleFoam's default paths and interFoam maintain it; "
                "this driver does not. Refusing rather than freezing the boundary.");
        }
        // fan: its jump is recomputed from the curve at every pressure assembly (fanFvPatchFields.C:45-161), which
        // DeviceSimpleSolver does (computeFanJump) on gpuPimpleFoam's path and on gpuSimpleFoam's (fanMaintained)
        // advective: its refValue and valueFraction are rebuilt from the old-time patch values and the flux at every
        // updateCoeffs (advectiveFvPatchField.C:171-319), which gpuPimpleFoam's device path does on U
        // (DeviceSimpleSolver::updateAdvective) and interFoam's device loop (advectiveMaintained); on a steady driver
        // OpenFOAM itself stops at that updateCoeffs. acousticWaveTransmissive is advective with a constant speed
        // (acousticWaveTransmissiveFvPatchField.C:103-107), kept where advective is.
        // turbulentDigitalFilterInlet: a new value at each time index (turbulentDigitalFilterInletFvPatchField.C:376-403),
        // which DeviceSimpleSolver::updateDfmInlets draws (turbulentInletMaintained); turbulentDFSEMInlet the same
        // (turbulentDFSEMInletFvPatchVectorField.C:873-984), and turbulentInlet (turbulentInletFvPatchField.C:149-189)
        const bool frozen =
            (b.type == "fixedMean" && !fixedMeanMaintained)
         || (b.type == "fanPressure" && !fanMaintained)
         || (b.type == "fan" && !fanMaintained)
         || (!advectiveMaintained && (b.type == "advective" || b.type == "acousticWaveTransmissive"))
         || (!turbulentInletMaintained && (b.type == "turbulentDigitalFilterInlet" || b.type == "turbulentDFSEMInlet"
                                           || b.type == "turbulentInlet"))
         || (!mappedMaintained && b.type == "mapped")
            // ...and the rest of the family: mappedField samples like mapped from its own dictionary
            // (mappedFieldFvPatchField.C:167-187), mappedFlowRate takes the sampled patch's flux
            // (mappedFlowRateFvPatchVectorField.C:107-182), outletMappedUniformInlet an outlet's flux-weighted mean once a
            // time step (outletMappedUniformInletFvPatchField.C:291-419)
         || (!mappedMaintained && (b.type == "mappedField" || b.type == "mappedFlowRate"
                                   || b.type == "outletMappedUniformInlet"))
            // ...and its other members (unit MAP2): the mixed pair's refValue and valueFraction from the sampled patch's
            // cells (mappedMixedFvPatchField.C:178-215, mappedMixedFieldFvPatchField.C:136-173), the two internal-value
            // types' writes into the patch's cells (mappedFixedInternalValueFvPatchField.C:98-183,
            // mappedFixedPushedInternalValueFvPatchField.C:98-111), mappedVelocityFlux's U and flux
            // (mappedVelocityFluxFixedValueFvPatchField.C:141-229) and, on T, the heat-addition inlet
            // (outletMappedUniformInletHeatAdditionFvPatchField.C:123-188)
         || (!mappedMaintained && (b.type == "mappedMixed" || b.type == "mappedMixedField"
                                   || b.type == "mappedFixedInternalValue" || b.type == "mappedFixedPushedInternalValue"
                                   || b.type == "mappedVelocityFlux" || b.type == "outletMappedUniformInletHeatAddition"))
         || (!codedMaintained && (b.type == "codedFixedValue" || b.type == "codedMixed"))
            // ...and the expression pair, evaluated where the coded pair runs (setupExprBCs, expr_bc_setup.cuh;
            // exprFixedValueFvPatchField.C:187-223, exprMixedFvPatchField.C:285-383)
         || (!codedMaintained && (b.type == "exprFixedValue" || b.type == "exprMixed"));
        if (frozen)
            throw std::runtime_error(
                std::string("brae: ") + driver + " builds " + fieldName + " patch '" + b.name
                + "' of type '" + b.type + "' from its file `value` and never updates it, where "
                "OpenFOAM recomputes it every updateCoeffs (fixedMeanFvPatchField / "
                "fanPressureFvPatchScalarField / fanFvPatchField / codedFixedValueFvPatchField / "
                "exprFixedValueFvPatchField / "
                "advectiveFvPatchField / acousticWaveTransmissiveFvPatchField / "
                "turbulentDigitalFilterInletFvPatchField / turbulentDFSEMInletFvPatchVectorField / "
                "turbulentInletFvPatchField / "
                "mappedFixedValueFvPatchField / mappedFieldFvPatchField / mappedFlowRateFvPatchVectorField / "
                "outletMappedUniformInletFvPatchField / mappedMixedFvPatchField / mappedMixedFieldFvPatchField / "
                "mappedFixedInternalValueFvPatchField / mappedFixedPushedInternalValueFvPatchField / "
                "mappedVelocityFluxFixedValueFvPatchField / outletMappedUniformInletHeatAdditionFvPatchField). "
                "gpuPimpleFoam maintains these per step (the last three and the mapped family on U only), interFoam "
                "advective, acousticWaveTransmissive, the synthetic-turbulence inlets and the mapped family on U, "
                "gpuSimpleFoam and rhoSimpleFoam's default path the coded and expression pairs, the mapped family and the "
                "synthetic-turbulence inlets on U, "
                "rhoSimpleFoam's default path also the heat-addition inlet on T, "
                "and gpuSimpleFoam also fan and fanPressure; this driver does not. Refusing rather than freezing the "
                "boundary.");
    }
}

// fixedEnergy, gradientEnergy and mixedEnergy are the energy's conditions, the types basicThermo::heBoundaryTypes gives he
// from T's (basicThermo.C:197-231), each updateCoeffs evaluating T's patch first (Tw.evaluate(),
// fixedEnergyFvPatchScalarField.C:108, gradientEnergyFvPatchScalarField.C:109, mixedEnergyFvPatchScalarField.C:118). On T
// itself, T's patch is that condition, whose evaluate calls its own updateCoeffs again before it is updated
// (fvPatchField.C:328): OpenFOAM recurses until the stack is gone (local OpenFOAM v2412 on a rhoSimpleFoam channel: a
// segmentation fault at the first EEqn, no message). The factory built the three as their base classes, a fixedValue, a
// fixedGradient and a mixed, and the solver ran on. So T's read sites call this and refuse them by name.
inline void refuseEnergyTypeOnT(const FieldData<scalar>& fd, const char* driver)
{
    for (const auto& b : fd.boundary)
    {
        if (b.type == "fixedEnergy" || b.type == "gradientEnergy" || b.type == "mixedEnergy")
        {
            throw std::runtime_error(
                std::string("brae: ") + driver + ": T patch '" + b.name + "' is `" + b.type + "`, the energy's "
                "condition for a T patch, not T's own: its updateCoeffs evaluates T's patch first (Tw.evaluate()), "
                "which is itself, and OpenFOAM recurses until it crashes. Give T the condition the energy's is derived "
                "from (fixedValue, fixedGradient, mixed).");
        }
    }
}

// calculated and extrapolatedCalculated on T keep their type on he (basicThermo::heBoundaryTypes, basicThermo.C:198-233), and
// the first energy assembly asks it for coefficients: OpenFOAM stops at Time = 1 (calculatedFvPatchField.C:138-197)
template <class Patch>
inline void refuseCalculatedT(const FieldData<scalar>& fd, const std::vector<Patch>& patches, const char* driver)
{
    // CONTROL BRAE_CONTROL_THERMO_CALCULATED_T_ACCEPTED=1: run on the patch's value, as before
    static const bool accepted = [] {
        const bool on = std::getenv("BRAE_CONTROL_THERMO_CALCULATED_T_ACCEPTED") != nullptr;
        if (on) std::printf("CONTROL BRAE_CONTROL_THERMO_CALCULATED_T_ACCEPTED INJECTED: a calculated or "
                            "extrapolatedCalculated T patch runs on its value\n");
        return on;
    }();
    if (accepted) return;
    for (const auto& b : fd.boundary)
    {
        if (b.type != "calculated" && b.type != "extrapolatedCalculated") continue;
        const auto it = std::find_if(patches.begin(), patches.end(), [&](const Patch& p) { return p.name == b.name; });
        if (it != patches.end() && isConstraintPatchType(it->type)) continue;   // the patch's own type replaces it
        throw std::runtime_error(
            std::string("brae: ") + driver + ": T patch '" + b.name + "' is `" + b.type + "`, which he takes as its own "
            "type, and OpenFOAM's first energy equation stops on it at Time = 1: \"cannot be called for a "
            "calculatedFvPatchField\". Give T a condition he is derived from (fixedValue, zeroGradient, fixedGradient, "
            "mixed).");
    }
}

// An `expression` PatchFunction1 -- uniformFixedValue's `uniformValue { type expression; ... }` -- is evaluated by
// uniformFixedValueFvPatchField::updateCoeffs at every assembly of its field (uniformFixedValueFvPatchField.C:171-182,
// `operator==(refValueFunc_->value(t))`). The factory builds the patch (UniformFixedValueExprPatchField), and only
// rhoSimpleFoam evaluates it, on T: its OF-mirror (rhoSimpleFoam_cpp.cu, rhoCreateFields.cu) and its default device path
// (DeviceSimpleSolver::evaluateTExpressions); every other driver, and either rhoSimpleFoam path on any other field, held
// the patch at its file `value` for the whole run. So those call this at their read sites and refuse by name.
// BRAE_CONTROL_EXPRESSION_FROZEN=1: unrefused, as before (tests/frozen_bc_refusals_vs_openfoam.sh).
template<class T>
inline void refuseFrozenExpressionBC(
    const FieldData<T>&  fd,
    const std::string&   fieldName,
    const char*          driver)
{
    if (std::getenv("BRAE_CONTROL_EXPRESSION_FROZEN") != nullptr)
    {
        return;
    }
    for (const auto& b : fd.boundary)
    {
        if (b.hasPatchExpr)
        {
            throw std::runtime_error(
                std::string("brae: ") + driver + " builds " + fieldName + " patch '" + b.name + "' of type '" + b.type
                + "' with an `expression` uniformValue and never evaluates it, where OpenFOAM evaluates it at every "
                "updateCoeffs (uniformFixedValueFvPatchField.C:171-182). Only rhoSimpleFoam evaluates an expression, "
                "on T. Refusing rather than holding the patch at its `value`.");
        }
    }
}

// The patch-field types whose dictionary constructor never reads `useImplicit`: it calls its base's constructor without
// the dictionary and no fvPatchFieldBase::readDict (fvPatchFieldBase.C:106-110) follows, so the flag stays false
// (fvPatchFieldBase.C:57-64) and OpenFOAM ignores the entry everywhere, its write included (fvPatchField.C:387-390).
// The dictionary selector reads no flag of its own (fvPatchFieldNew.C:129-176). The bypass, per type (OpenFOAM v2412):
//   advective; acousticWaveTransmissive, waveTransmissive advectiveFvPatchField.C:85, via it
//                                                          (acousticWaveTransmissiveFvPatchField.C:72,
//                                                          waveTransmissiveFvPatchField.C:75)
//   atmBoundaryLayerInletEpsilon, -K, -Omega             their .C:63, :62, :61
//   constant-, dynamic-, timeVaryingAlphaContactAngle    alphaContactAngleTwoPhaseFvPatchScalarField.C:70
//   externalCoupledTemperature                           externalCoupledTemperatureMixedFvPatchScalarField.C:121
//   externalWallHeatFluxTemperature                      externalWallHeatFluxTemperatureFvPatchScalarField.C:88
//   fixedJumpAMI; uniformJumpAMI                         fixedJumpAMIFvPatchField.C:66; uniformJumpAMIFvPatchField.C:67
//   freestreamPressure                                   freestreamPressureFvPatchScalarField.C:55
//   humidityTemperatureCoupledMixed                      humidityTemperatureCoupledMixedFvPatchScalarField.C:214
//   interfaceCompression                                 interfaceCompressionFvPatchScalarField.C:53
//   prghPermeableAlphaTotalPressure                      prghPermeableAlphaTotalPressureFvPatchScalarField.C:65
//   turbulentMixingLengthDissipationRateInlet, -Frequency- their .C:85, :81
//   wallHeatTransfer                                     wallHeatTransferFvPatchScalarField.C:72
//   compressible::turbulentTemperatureCoupledBaffleMixed turbulentTemperatureCoupledBaffleMixedFvPatchScalarField.C:99
//   compressible::thermalBaffle1D<...>                   thermalBaffle1DFvPatchScalarField.C:99
//   smoluchowskiJumpT                                    rhoCentralFoam/BCs/T/smoluchowskiJumpTFvPatchScalarField.C:85
// MEASURED (Arrhenius 6892426, the row fixtures, OpenFOAM with the entry against without it): atmBoundaryLayerInletK on
// k (pimpleFoam, interFoam), wallHeatTransfer on T (rhoSimpleFoam, rhoCentralFoam), constantAlphaContactAngle on
// alpha.water (interFoam): 0 in every field, and no lduPrimitiveAssembly in the log
inline bool openFoamNeverReadsUseImplicit(const std::string& type)
{
    static const char* const never[] = {
        "advective", "acousticWaveTransmissive",
        "waveTransmissive", "atmBoundaryLayerInletEpsilon", "atmBoundaryLayerInletK", "atmBoundaryLayerInletOmega",
        "constantAlphaContactAngle", "dynamicAlphaContactAngle", "timeVaryingAlphaContactAngle",
        "externalCoupledTemperature", "externalWallHeatFluxTemperature", "fixedJumpAMI",
        "uniformJumpAMI", "freestreamPressure", "humidityTemperatureCoupledMixed", "interfaceCompression",
        "prghPermeableAlphaTotalPressure", "turbulentMixingLengthDissipationRateInlet",
        "turbulentMixingLengthFrequencyInlet", "wallHeatTransfer", "compressible::turbulentTemperatureCoupledBaffleMixed",
        "smoluchowskiJumpT",
        // the three radiation conditions: their dictionary constructors bypass the base class's
        // (mixedFvPatchScalarField(p, iF), MarshakRadiationFvPatchScalarField.C:77, MarshakRadiationFixedTemperature
        // FvPatchScalarField.C:77; fixedGradientFvPatchScalarField(p, iF), fixedIncidentRadiationFvPatchScalarField.C:
        // 76), so useImplicit_ stays false (fvPatchFieldBase.C:46-51). MEASURED, local OpenFOAM v2412 on the bc_rows
        // channel: fixedIncidentRadiation with useImplicit true and false, every field identical (0.0) at iteration 20
        "MarshakRadiation", "MarshakRadiationFixedTemperature", "fixedIncidentRadiation"};
    for (const char* n : never)
    {
        if (type == n) return true;
    }
    return type.rfind("compressible::thermalBaffle1D<", 0) == 0;
}

// The polyPatch type of `patch` in the boundary file of the case the field file `fieldPath` (<case>/<time>/<field>)
// belongs to; "" when either cannot be read
inline std::string polyPatchTypeOf(
    const std::string& fieldPath,
    const std::string& patch)
{
    const std::size_t a = fieldPath.find_last_of('/');
    if (a == std::string::npos) return "";
    const std::size_t b = fieldPath.find_last_of('/', a == 0 ? 0 : a - 1);
    const std::string caseDir = (b == std::string::npos) ? std::string(".") : fieldPath.substr(0, b);
    std::ifstream f(caseDir + "/constant/polyMesh/boundary");
    if (!f) return "";
    const std::string text = stripFoamComments(std::string((std::istreambuf_iterator<char>(f)),
                                                           std::istreambuf_iterator<char>()));
    std::size_t i = text.find("FoamFile");
    i = (i == std::string::npos) ? 0 : text.find('}', i);
    if (i == std::string::npos) return "";
    std::istringstream ts(text.substr(i + 1));
    std::string tok, prev;
    while (ts >> tok)
    {
        if (tok == "{" && prev == patch)
        {
            std::string k, v;
            while (ts >> k && k != "}")
            {
                if (k != "type") continue;
                ts >> v;
                while (!v.empty() && v.back() == ';') v.pop_back();
                return v;
            }
            return "";
        }
        prev = tok;
    }
    return "";
}

// A polyPatch whose class answers masterImplicit() (cyclicPolyPatch.H:365-368, cyclicAMIPolyPatch.H:369-372,
// mappedPolyPatch.H:260-263, mappedWallPolyPatch.H:262-265, and the classes derived from them: cyclicSlip,
// nonuniformTransformCyclic, cyclicACMI, cyclicPeriodicAMI, mappedWallVariableThickness). Any other polyPatch inherits
// polyPatch::masterImplicit, which is NotImplemented (polyPatch.H:349-354)
inline bool polyPatchAnswersMasterImplicit(const std::string& polyType)
{
    static const char* const answers[] = {
        "cyclic", "cyclicSlip", "nonuniformTransformCyclic", "cyclicAMI", "cyclicACMI", "cyclicPeriodicAMI",
        "mappedPatch", "mappedWall", "mappedWallVariableThickness"};
    for (const char* n : answers)
    {
        if (polyType == n) return true;
    }
    return false;
}

// `useImplicit true` on a patch. What OpenFOAM v2412 does with it, read from its source and measured on the row
// fixtures (Arrhenius 6892426, OpenFOAM with the entry against without it):
//  - a type whose constructor never reads it (openFoamNeverReadsUseImplicit): nothing. Run, with a notice.
//  - a field no matrix of the driver solves (inertWhy: nut, alphat, rhoCentralFoam's p, U without a momentum solve):
//    fvMatrix::checkImplicit reads the flag on the solved field's own matrix only (fvMatrix.C:321-352), so nothing.
//    Measured: nut on simpleFoam, alphat on rhoSimpleFoam, p on rhoCentralFoam, U on interFoam with its momentum
//    predictor off: 0 in every field.
//  - a solved vector field (U): the solve stops, "Implicit option is not allowed for type: vector"
//    (fvMatrixSolve.C:116-120). Measured on simpleFoam, pimpleFoam, rhoSimpleFoam and (viscous) rhoCentralFoam.
//  - a solved scalar field (p, p_rgh, k, epsilon, omega, alpha.water, he through T, heThermo.C:86): its solve builds an
//    lduPrimitiveMeshAssembly (fvScalarMatrix.C:189-191), whose update asks the patch's polyPatch masterImplicit()
//    (lduPrimitiveMeshAssemblyTemplates.C:58-60). A patch or wall polyPatch does not answer it: the solve stops,
//    "Not implemented" from polyPatch::masterImplicit (polyPatch.H:349-354). Measured on all five solvers (k, epsilon,
//    omega on walls and inlets; p; p_rgh; alpha.water; T). A coupled or mapped polyPatch answers it and the matrix is
//    assembled: its faces joined, or (single region, mappedPatchBaseI.H:301-304) the patch left out of the boundary
//    diagonal and source (fvMatrix.C:122-221). That assembly is not ported but for turbulentTemperatureRadCoupledMixed
//    on T (portedType): refused by name.
// So brae stops where OpenFOAM stops, with OpenFOAM's message, before any step (OpenFOAM stops at the field's first
// solve and writes nothing). portedType: a condition type whose useImplicit the driver carries (thermal_patch_fields.cuh);
// null: none. BRAE_CONTROL_USE_IMPLICIT_IGNORED=1: every entry read past, as brae did before it refused any.
template<class T>
inline void refuseUseImplicit(
    const FieldData<T>&  fd,
    const std::string&   fieldName,
    const char*          driver,
    const char*          portedType = nullptr,
    const char*          inertWhy = nullptr)
{
    if (std::getenv("BRAE_CONTROL_USE_IMPLICIT_IGNORED") != nullptr)
    {
        return;
    }
    for (const auto& b : fd.boundary)
    {
        if (!b.useImplicit) continue;
        if (portedType && b.type == portedType) continue;
        const std::string where = std::string(driver) + ": " + fieldName + " patch '" + b.name + "'";
        if (openFoamNeverReadsUseImplicit(b.type))
        {
            noticeEquivalent(where,
                             "`useImplicit true` read past: OpenFOAM's " + b.type + " constructor never reads the "
                             "entry (it bypasses fvPatchFieldBase::readDict, fvPatchFieldBase.C:106-110), so OpenFOAM "
                             "ignores it, and does not write it back (fvPatchField.C:387-390)");
            continue;
        }
        if (inertWhy)
        {
            noticeEquivalent(where,
                             std::string("`useImplicit true` read past: ") + inertWhy
                             + ", and OpenFOAM reads the flag only on a solved field's matrix (fvMatrix.C:321-352), "
                             "so its answer is the same without it. OpenFOAM writes the entry back "
                             "(fvPatchField.C:387-390); brae's write does not");
            continue;
        }
        const std::string head = std::string("brae: ") + driver + ": " + fieldName + " patch '" + b.name + "' (type `"
                               + b.type + "`) sets `useImplicit true`. ";
        if (std::is_same<T, scalar>::value == false)
        {
            throw std::runtime_error(
                head + "OpenFOAM stops on it at " + fieldName + "'s first solve: \"FOAM FATAL ERROR: Implicit option "
                "is not allowed for type: vector\" (fvMatrix<Type>::solveSegregated, fvMatrixSolve.C:116-120). "
                "Stopping as OpenFOAM does.");
        }
        const std::string polyType = polyPatchTypeOf(b.sourcePath, b.name);
        if (!polyType.empty() && !polyPatchAnswersMasterImplicit(polyType))
        {
            throw std::runtime_error(
                head + "OpenFOAM stops on it at " + fieldName + "'s first solve: the solve assembles the matrix "
                "(fvScalarMatrix.C:189-191), whose lduPrimitiveMeshAssembly::update asks the " + polyType
                + " polyPatch masterImplicit() (lduPrimitiveMeshAssemblyTemplates.C:58-60), and polyPatch's is "
                "\"FOAM FATAL ERROR: Not implemented\" (polyPatch.H:349-354). Stopping as OpenFOAM does.");
        }
        throw std::runtime_error(
            head + "OpenFOAM reads it on this type (fvPatchFieldBase.C:109) and assembles " + fieldName + "'s matrix "
            "with it (fvScalarMatrix.C:189-214): the " + (polyType.empty() ? std::string("patch's") : polyType)
            + " polyPatch's faces joined implicitly, or, a mapped patch in one region, the patch left out of the "
            "boundary diagonal and source (lduPrimitiveMeshAssemblyTemplates.C:58-104, fvMatrix.C:122-221). brae does "
            "not port that assembly for this patch. Refusing rather than running another scheme: remove the entry "
            "from both codes' case to compare them.");
    }
}

} // namespace brae
