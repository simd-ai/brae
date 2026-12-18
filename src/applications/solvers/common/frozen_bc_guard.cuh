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
#include "foam_field_reader.cuh"
#include <cstdlib>
#include <stdexcept>
#include <string>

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

// `useImplicit true` on a patch (fvPatchFieldBase::readDict, fvPatchFieldBase.C:109, for every patch field).
// OpenFOAM reads the flag in four places only: the matrix of the field it is on, at its construction
// (fvMatrix::checkImplicit, fvMatrix.C:321-352, on psi's own patches) and its solve (a scalar's assembled solve,
// fvScalarMatrix.C:189-214, which joins a coupled patch's faces implicitly and leaves any other patch out of the
// boundary diagonal and source, lduPrimitiveMeshAssemblyTemplates.C:58-104, fvMatrix.C:122-221; a vector's or
// tensor's solve stops on it, fvMatrixSolve.C:116-120); heThermo's copy of T's flags onto he (heThermo.C:86);
// turbulentTemperatureRadCoupledMixed's own source (turbulentTemperatureRadCoupledMixedFvPatchScalarField.C:655-656);
// and the write (fvPatchField.C:387-390). basic/simpleFoam/implicitAMI sets it on p's two cyclicAMI patches;
// simpleFoam coupled through the interface and read past it: on validation/implicitAMI, brae restarted from
// OpenFOAM's write was 1.2e-02 from OpenFOAM's own restart, and both codes started from the same p with the entry
// removed agreed to 1e-12 (Arrhenius 6099438). Refused by name, as interFoam's writer does.
// portedType: a condition type whose useImplicit the driver carries (rhoSimpleFoam's and rhoCentralFoam's
// turbulentTemperatureRadCoupledMixed on T, thermal_patch_fields.cuh); null: none.
// inertWhy: why no matrix of this driver has the field as its solved field, so OpenFOAM's answer does not depend on
// the flag (the write above re-emits it, brae's does not): a notice naming the patch in place of the refusal; null:
// refused. BRAE_CONTROL_USE_IMPLICIT_IGNORED=1: unrefused, as before.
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
        // the three radiation conditions never read the flag: their dictionary constructors bypass the base class's
        // (mixedFvPatchScalarField(p, iF), MarshakRadiationFvPatchScalarField.C:77, MarshakRadiationFixedTemperature
        // FvPatchScalarField.C:77; fixedGradientFvPatchScalarField(p, iF), fixedIncidentRadiationFvPatchScalarField.C:
        // 76), so fvPatchFieldBase::readDict (fvPatchFieldBase.C:106-109) never runs and useImplicit_ stays false
        // (fvPatchFieldBase.C:46-51). MEASURED, local OpenFOAM v2412 on the bc_rows channel: fixedIncidentRadiation
        // with useImplicit true and false, every field identical (0.0) at iteration 20; the flag is not written back
        // either (fvPatchField.C:387-390)
        if (b.type == "MarshakRadiation" || b.type == "MarshakRadiationFixedTemperature"
            || b.type == "fixedIncidentRadiation")
        {
            continue;
        }
        if (inertWhy)
        {
            noticeEquivalent(std::string(driver) + ": " + fieldName + " patch '" + b.name + "'",
                             std::string("`useImplicit true` read past: ") + inertWhy
                             + ", and OpenFOAM reads the flag only on a solved field's matrix (fvMatrix.C:321-352), "
                             "so its answer is the same without it. OpenFOAM writes the entry back "
                             "(fvPatchField.C:387-390); brae's write does not");
            continue;
        }
        throw std::runtime_error(
            std::string("brae: ") + driver + ": " + fieldName + " patch '" + b.name + "' (type `" + b.type
            + "`) sets `useImplicit true`, which OpenFOAM reads on every patch field (fvPatchFieldBase.C:109) and "
            "honours in the solve of " + fieldName + "'s matrix: a scalar's solve assembles the patch "
            "(fvMatrix.C:321-352, fvScalarMatrix.C:189-214; a coupled patch's faces joined implicitly, any other patch "
            "left out of the boundary diagonal and source) and a vector's solve stops on it (fvMatrixSolve.C:116-120). "
            "brae does not port that for this patch. Refusing rather than running another scheme: remove the entry "
            "from both codes' case to compare them.");
    }
}

} // namespace brae
