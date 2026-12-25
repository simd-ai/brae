// rhoCentralCreateFields_cpp.cu -- createFields.H, createFieldRefs.H and the thermo's construction. See the header.
#include "rhoCentralCreateFields_cpp.cuh"
#include "rhoCentralThermo.cuh"

#include "foam_field_reader.cuh"
#include "geometric_field.cuh"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace brae {
namespace cpu {
namespace rhoCentral {

using namespace brae::rhoCentral;

// The nozzle boundaries the shared patch-field factory does not build (milestone H): totalTemperature,
// waveTransmissive and totalPressure's isentropic (psi) form start as the fixedValue of their written `value` (OpenFOAM's dictionary constructors read it;
// advective's mixed starts with valueFraction 0 and refValue = value, the same patch value). The CUDA arm recomputes
// them each step where OpenFOAM's updateCoeffs runs (device_boundary.cuh: deviceUpdateTotalTemperature, and
// deviceUpdateWaveTransmissive on a mixed face). The host reference arm refuses them.
static FieldData<scalar> asBuilt(FieldData<scalar> fd, scalar startTime)
{
    for (PatchFieldData<scalar>& e : fd.boundary)
    {
        // uniformTotalPressure and rotatingTotalPressure, the same way: without a `value`, p0 at the start time
        // (uniformTotalPressureFvPatchScalarField.C:70-74) or totalPressure's p0 (rotatingTotalPressure's constructor
        // is totalPressure's, :57-72)
        if ((e.type == "uniformTotalPressure" || e.type == "rotatingTotalPressure") && !e.hasValue)
        {
            e.hasValue = true;
            e.valueUniform = e.inletUniform;
            e.uniformValue = e.hasP0Function1 ? e.p0Function1.value(startTime) : e.inletUniformValue;
            e.values = e.inletValues;
        }
        if (e.type == "uniformTotalPressure" || e.type == "rotatingTotalPressure")
        {
            e.type = "fixedValue";
        }
        // totalPressure, both forms rhoCentralFoam runs (the psi form, milestone H; the rho form, milestone K): its
        // dictionary constructor takes `value` when written, else p0 (totalPressureFvPatchScalarField.C); fanPressure's
        // is totalPressure's (fanPressureFvPatchScalarField.C:80-90)
        if ((e.type == "totalPressure" || e.type == "fanPressure") && !e.hasValue)
        {
            e.hasValue = true;
            e.valueUniform = e.inletUniform;
            e.uniformValue = e.inletUniformValue;
            e.values = e.inletValues;
        }
        // ...and advective and acousticWaveTransmissive on p, waveTransmissive's family (isAdvectiveFamily): their mixed
        // starts with valueFraction 0 and refValue = value (advectiveFvPatchField.C:91-99), the written value
        if (e.type == "totalTemperature" || e.type == "waveTransmissive" || e.type == "smoluchowskiJumpT"
            || e.type == "totalPressure" || e.type == "advective" || e.type == "acousticWaveTransmissive"
            || e.type == "fanPressure")
            e.type = "fixedValue";
    }
    return fd;
}
// maxwellSlipU (milestone I) starts as its written `value` too (partialSlip's dictionary constructor reads it, and
// refValue/valueFraction beside it); the CUDA arm evaluates it as partialSlip from the step's first U.correctBC on.
// smoluchowskiJumpT above: a mixed patch, fixesValue(), built from its value.
static FieldData<vector> asBuiltU(FieldData<vector> fd)
{
    for (PatchFieldData<vector>& e : fd.boundary)
        if (e.type == "maxwellSlipU") e.type = "fixedValue";
    return fd;
}

State createFields(const Case& cs, PatchFields& pf, int control)
{
    const std::string dir = cs.caseDir + "/" + cs.startName;
    const GasCoeffs& g = cs.gas;
    State s;

    // the thermo reads p and T (basicThermo.C), U is read by createFields.H; each patch is evaluated on construction
    {
        // syringePressure and plenumPressure are built as themselves: their value at the start is their own (the
        // syringe's from its state at the start time, syringePressureFvPatchScalarField.C:70-71), and the CUDA arm
        // advances their state (cs.pfState)
        PressureFamilyScope carried(carriesSyringePressure | carriesPlenumPressure | carriesOutletMachNumber, cs.startTime);
        pf.p = buildField(asBuilt(readField<scalar>(dir + "/p"), cs.startTime), cs.patches, cs.nC);
    }
    {
        // T's thermal conditions (Case::thermal) are built as what they are between updates; the CUDA arm recomputes them
        // (rhoCentralStep.cu, updateThermalPatches) and the host reference refuses them (rhoCentralFoam.cu)
        ThermalPatchScope carried;
        // ...and the coupled ones of unit TBAF (thermalBaffle1D, turbulentTemperatureCoupledBaffleMixed,
        // turbulentTemperatureRadCoupledMixed, humidityTemperatureCoupledMixed): built as the mixed patch they are between
        // updates, holding the file's value until the first, :265's (fv_patch_field.cuh); the CUDA arm samples the other
        // side of each pair there and at the e matrix's construction
        ThermalCouplingScope coupled;
        // ...and fixedMeanOutletInlet, whose refValue the CUDA arm holds to the mean at each Tw.evaluate() (Case::fmT,
        // updateFixedMeanT) and whose switch is T's inletOutlet one (cs.ioT)
        GenericUpdateScope carriedMean(carriesFixedMeanOutletInlet);
        // fixedJump and uniformJump on T across a cyclic pair (Case::tJumps): built as the factory's placeholder, which
        // nothing evaluates (a coupled patch holds no flat face); the CUDA arm carries their jump on e
        PressureFamilyScope jumps(carriesJumpCyclic, cs.startTime);
        // uniformFixedValue with a `table` uniformValue (Case::tTables): claimed here, so the factory builds the patch as
        // the fixed value it is between updates -- the file's `value`, or without one the table at the start time, as
        // the dictionary constructor evaluates it (uniformFixedValueFvPatchField.C:69-76). The CUDA arm sets it from the
        // table at each step's :265 (rhoCentralStep.cu, updateTTables); the host reference refuses it
        FieldData<scalar> Tfd = readField<scalar>(dir + "/T");
        for (PatchFieldData<scalar>& e : Tfd.boundary)
        {
            if (e.type == "uniformFixedValue" && e.hasUniformValueTable && e.unsupportedFunction1 == "table")
            {
                e.unsupportedFunction1.clear();
                if (!e.hasValue)
                {
                    e.valueUniform = true;
                    e.uniformValue = e.uniformValueTable.value(cs.startTime);
                    e.hasValue = true;
                }
            }
        }
        pf.T = buildField(asBuilt(std::move(Tfd), cs.startTime), cs.patches, cs.nC);
    }
    {
        // the U conditions the CUDA arm updates where OpenFOAM's updateCoeffs or evaluate runs (rhoCentralControls.cu,
        // isGenericUpdateU; rhoCentralStep.cu, updateGenericU and evaluateFluxCorrectedU); the host reference refuses them.
        // supersonicFreestream is built as the mixed it is between updates, its refValue the file's value and its
        // valueFraction 1 (supersonicFreestreamFvPatchVectorField.C:76-84); the CUDA arm sets both at :232 (Case::ssfU)
        // The opening baffles are built with their dictionary's open fraction, which the CUDA arm moves at :232 with
        // the areas of the wall and the pair (updateActiveBaffles)
        // swirlFanVelocity across a cyclic pair (Case::swirls): built as the factory's placeholder carrying its spec;
        // the CUDA arm forms its jump at :232 and carries it in grad(U) and snGrad(U)
        GenericUpdateScope carried(carriesRotatingPiov | carriesFluxCorrectedVelocity | carriesFixedShearStress
                                   | carriesPressurePIDControl | carriesSupersonicFreestream | carriesActiveBaffle
                                   | carriesSwirlFanVelocity);
        pf.U = buildField(asBuiltU(readField<vector>(dir + "/U")), cs.patches, cs.nC);
    }
    s.p = pf.p.internal;
    s.T = pf.T.internal;
    s.U = pf.U.internal;
    // createFields.H: compressible::turbulenceModel::New(rho, U, phi, thermo) -- the RAS model reads its fields here
    if (cs.ras)
        pf.ras = std::make_shared<brae::compressibleRAS::Case>(
            brae::compressibleRAS::readCase(cs.caseDir, dir, cs.m, cs.g, cs.patches, pf.U, cs.lts,
                                             cs.fvSolution.get(), cs.turbulenceProperties.get()));
    evaluatePatches(pf.p, s.p, cs, s.pB);
    // ...but uniformDensityHydrostaticPressure keeps its file `value` until :287's first p.correctBoundaryConditions():
    // the dictionary constructor reads it and evaluates only without one (uniformDensityHydrostaticPressureFvPatch
    // ScalarField.C:66-69), and createFields.H's thermo, rho and the first step's fluxes read it. The CUDA arm sets the
    // formula at :287 (rhoCentralStep.cu, updatePressureBoundaries). MEASURED on the bc row rhoCentralFoam/
    // uniformDensityHydrostaticPressure with the formula from the start: p 1.55e-05 from OpenFOAM (Arrhenius 6724584).
    // CONTROL BRAE_CONTROL_START_VALUE_EVALUATED=1 (in the class): the formula from the start
    {
        std::size_t k = 0;
        for (std::size_t pi = 0; pi < cs.patches.size(); ++pi)
        {
            if (cs.coupledPatch(pi)) continue;
            fvPatchField<scalar>& b = *pf.p.boundary[pi];
            if (dynamic_cast<UniformDensityHydrostaticPressurePatchField*>(&b))
            {
                b.startFromValue();
                const std::vector<scalar>& v = b.value();
                for (label i = 0; i < cs.patches[pi].size; ++i)
                {
                    s.pB[k + static_cast<std::size_t>(i)] = v[static_cast<std::size_t>(i)];
                }
            }
            k += static_cast<std::size_t>(cs.patches[pi].size);
        }
    }
    evaluatePatches(pf.T, s.T, cs, s.TB);
    // ...but a uniformFixedGradient or uniformMixed T with a `value` keeps it until its first update, as U's below
    // (uniformFixedGradientFvPatchField.C:73-80, uniformMixedFvPatchField.C:111-118); the thermo and :265 read it
    {
        // CONTROL BRAE_CONTROL_RCF_T_START_VALUE_EVALUATED=1: such a T evaluated from the start, as before
        static const bool evaluated = [] {
            const bool c = std::getenv("BRAE_CONTROL_RCF_T_START_VALUE_EVALUATED") != nullptr;
            if (c)
            {
                std::printf("CONTROL BRAE_CONTROL_RCF_T_START_VALUE_EVALUATED INJECTED: a uniformFixedGradient or "
                            "uniformMixed T evaluated from the start; this run's numbers are deliberately wrong\n");
                std::fflush(stdout);
            }
            return c;
        }();
        const FieldData<scalar> Tfd = evaluated ? FieldData<scalar>() : readField<scalar>(dir + "/T");
        label k0 = 0;
        for (std::size_t pi = 0; pi < cs.patches.size() && !evaluated; ++pi)
        {
            if (cs.coupledPatch(pi)) continue;
            const FvPatch& p = cs.patches[pi];
            const PatchFieldData<scalar>* d = findPatchEntry(Tfd, p);
            if (d && d->hasValue && pf.T.boundary[pi]->keepsFileValue())
                for (label i = 0; i < p.size; ++i)
                    s.TB[static_cast<std::size_t>(k0 + i)] = d->valueUniform ? d->uniformValue
                                                                            : d->values[static_cast<std::size_t>(i)];
            k0 += p.size;
        }
    }
    // timeVaryingMappedFixedValue on U keeps the file's `value` until its first updateCoeffs, :232's (the dictionary
    // constructor maps only without one, timeVaryingMappedFixedValueFvPatchField.C:69-76), and :221's fvc::grad(U) and the
    // first step's fluxes read it; the CUDA arm sets the mapped values at :232 (rhoCentralMappedBCs.cuh). The class's
    // control BRAE_CONTROL_MAPPED_AT_CONSTRUCTION=1 maps from the start
    for (std::size_t pi = 0; pi < cs.patches.size(); ++pi)
    {
        fvPatchField<vector>& b = *pf.U.boundary[pi];
        if (dynamic_cast<TimeVaryingMappedPatchField<vector>*>(&b))
        {
            b.startFromValue();
        }
    }
    evaluatePatches(pf.U, s.U, cs, s.UB);
    for (label k = 0; k < cs.nB; ++k)   // a transform face's construction-time evaluate, in OpenFOAM's arithmetic
        if (cs.bUTransform[k]) s.UB[k] = transformPatchU(cs.bUTransform[k], cs.bUR[k], s.U[cs.bCell[k]], controlNone);
    // A U patch whose dictionary constructor keeps the file's `value` and runs no updateCoeffs when the entry is there
    // holds that value until the first U.correctBoundaryConditions() (rhoCentralFoam.C:232): rotatingWallVelocity
    // (rotatingWallVelocityFvPatchVectorField.C:63-67) and uniformNormalFixedValue (uniformNormalFixedValueFvPatch
    // VectorField.C:60-63). brae's classes form the wall or normal velocity at construction or at evaluate
    // (fv_patch_field.cuh), which the device takes as the value :232 evaluates to; the start state, rhoU_b with it,
    // takes the file's value. Measured on the row fixture (Arrhenius 6708149): the computed value from the start was
    // 7.2e-04 (rotatingWallVelocity) and 3.6e-03 (uniformNormalFixedValue) off OpenFOAM's p after 200 steps.
    {
        const FieldData<vector> Ufd = readField<vector>(dir + "/U");
        label k0 = 0;
        for (std::size_t pi = 0; pi < cs.patches.size(); ++pi)
        {
            if (cs.coupledPatch(pi)) continue;
            const FvPatch& p = cs.patches[pi];
            const PatchFieldData<vector>* d = findPatchEntry(Ufd, p);
            // ...and a uniformFixedGradient or uniformMixed with a `value` (fvPatchField::keepsFileValue): their
            // dictionary constructors read it and evaluate only without one (uniformFixedGradientFvPatchField.C:74-81,
            // uniformMixedFvPatchField.C:111-118), so it too stands until :232, and the first step's rhoU_b, rhoE_b,
            // directed interpolation and tauMC's grad(U) read it. MEASURED on the row fixture (uniformGradient
            // (120 0 0) on U's outlet, value (0 0 0)): the evaluated value from the start was 1.784e-04 (U outlet) off
            // OpenFOAM after 200 steps (Arrhenius 6717311). CONTROL BRAE_CONTROL_START_VALUE_EVALUATED=1: the evaluated
            // value from the start, as before.
            static const bool heldEvaluated = std::getenv("BRAE_CONTROL_START_VALUE_EVALUATED") != nullptr;
            const bool heldToEvaluate = !heldEvaluated && pf.U.boundary[pi]->keepsFileValue();
            // permeableAlphaPressureInletOutletVelocity too: its dictionary constructor reads `value` MUST_READ and
            // seeds refValue 0, valueFraction 1 without evaluating (pressurePermeableAlphaInletOutletVelocity
            // FvPatchVectorField.C:86-90); brae's mixed would evaluate those to 0
            // ...and every condition the CUDA arm updates at :232 from phi, rho_b or the cells (isFluxDrivenU,
            // rhoCentralControls.cu): each dictionary constructor reads the value and evaluates nothing
            // (pressureInletVelocityFvPatchVectorField.C:72, pressureNormalInletOutletVelocity...C:82-86,
            // pressureDirectedInletOutletVelocity...C:85-88, pressureInletOutletParSlipVelocity...C:83-86,
            // fixedNormalInletOutletVelocity...C:75-78, cylindricalInletVelocity...C:80, swirlInletVelocity...C:76,
            // swirlFlowRateInletVelocity...C:63; the flow-rate outlets read it where given, flowRateOutletVelocity...
            // C:59-91), so the start state and the first step's fluxes take it
            const bool fluxDriven = d && (d->type == "pressureInletVelocity" || d->type == "pressureInletUniformVelocity"
                                       || d->type == "pressureDirectedInletVelocity"
                                       || d->type == "pressureDirectedInletOutletVelocity"
                                       || d->type == "pressureNormalInletOutletVelocity"
                                       || d->type == "pressureInletOutletParSlipVelocity"
                                       || d->type == "flowRateOutletVelocity"
                                       || d->type == "matchedFlowRateOutletVelocity"
                                       || d->type == "cylindricalInletVelocity" || d->type == "swirlInletVelocity"
                                       || d->type == "swirlFlowRateInletVelocity"
                                       || d->type == "fixedNormalInletOutletVelocity");
            // ...and pressurePIDControlInletVelocity, a fixedValue whose dictionary constructor reads the value
            // (pressurePIDControlInletVelocityFvPatchVectorField.C:146), and rotatingPressureInletOutletVelocity, whose
            // pressureInletOutletVelocity constructor reads it and evaluates nothing (pressureInletOutletVelocity
            // FvPatchVectorField.C:72-99; the rotation sets refValue only, rotatingPressureInletOutletVelocity...C:37-50)
            const bool genericHeld = d && (d->type == "pressurePIDControlInletVelocity"
                                        || d->type == "rotatingPressureInletOutletVelocity");
            const bool keepsFileValue = d && d->hasValue
                                     && (d->type == "rotatingWallVelocity" || d->type == "uniformNormalFixedValue"
                                      || d->type == "permeableAlphaPressureInletOutletVelocity"
                                      || heldToEvaluate || (fluxDriven && !heldEvaluated) || genericHeld);
            if (keepsFileValue)
                for (label i = 0; i < p.size; ++i)
                    s.UB[static_cast<std::size_t>(k0 + i)] = d->valueUniform ? d->uniformValue
                                                                            : d->values[static_cast<std::size_t>(i)];
            k0 += p.size;
        }
    }
    // An inletOutlet patch keeps the file's `value` (inletOutletFvPatchField's dictionary constructor; brae's class keeps
    // it until a flux has switched it). On a restart that value is the step before's evaluation -- on an outflow face of T,
    // the cell's T a step older than the cell's own. THE CONTROL restartIoExtrapolate takes the cells instead.
    if (control == controlRestartIoExtrapolate)
        for (label k = 0; k < cs.nB; ++k)
            if (cs.bInletOutlet[k])
            {
                const label c = cs.bCell[k];
                s.UB[k] = s.U[c];
                s.pB[k] = s.p[c];
                s.TB[k] = s.T[c];
            }

    // heThermo::init (heThermo.C:58-90): he from (p, T) on cells and patches. heBoundaryCorrection sets a
    // gradientEnergy patch's gradient to snGrad(he), which every later evaluate recomputes before use.
    s.e.resize(cs.nC);
    s.eB.resize(cs.nB);
    for (label c = 0; c < cs.nC; ++c) s.e[c] = gasEs(s.p[c], s.T[c], g);
    for (label k = 0; k < cs.nB; ++k) s.eB[k] = gasEs(s.pB[k], s.TB[k], g);

    // hePsiThermo's constructor: calculate(p, T, he, psi, mu, alpha) -- T is re-derived from he even here. On the
    // patches, a T that fixesValue() keeps T_b and sets he_b = HE(p_b, T_b); any other inverts T_b = THE(he_b, ...).
    s.psi.resize(cs.nC);
    s.psiB.resize(cs.nB);
    for (label c = 0; c < cs.nC; ++c)
    {
        const GasTResult r = gasTEs(s.e[c], s.p[c], s.T[c], g);
        if (r.status)
            throw std::runtime_error("brae rhoCentralFoam: createFields: the e -> T inversion failed in cell "
                                     + std::to_string(c) + ".");
        s.T[c]   = r.T;
        s.psi[c] = gasPsi(s.p[c], s.T[c], g);
    }
    for (label k = 0; k < cs.nB; ++k)
    {
        if (pf.T.boundary[cs.bPatch[k]]->fixesValue())
        {
            s.eB[k] = gasEs(s.pB[k], s.TB[k], g);
        }
        else
        {
            const GasTResult r = gasTEs(s.eB[k], s.pB[k], s.TB[k], g);
            if (r.status)
                throw std::runtime_error("brae rhoCentralFoam: createFields: the e -> T inversion failed on "
                                         "boundary face " + std::to_string(k) + ".");
            s.TB[k] = r.T;
        }
        s.psiB[k] = gasPsi(s.pB[k], s.TB[k], g);
    }

    // createFields.H: rho = thermo.rho() = p*psi; rhoU = rho*U; rhoE = rho*(e + 0.5*magSqr(U))
    s.rho.resize(cs.nC);
    s.rhoU.resize(cs.nC);
    s.rhoE.resize(cs.nC);
    for (label c = 0; c < cs.nC; ++c)
    {
        s.rho[c]  = s.p[c]*s.psi[c];
        s.rhoU[c] = s.rho[c]*s.U[c];
        s.rhoE[c] = s.rho[c]*(s.e[c] + 0.5*magSqr(s.U[c]));
    }
    s.rhoB.resize(cs.nB);
    s.rhoUB.resize(cs.nB);
    s.rhoEB.resize(cs.nB);
    for (label k = 0; k < cs.nB; ++k)
    {
        s.rhoB[k]  = s.pB[k]*s.psiB[k];
        s.rhoUB[k] = s.rhoB[k]*s.UB[k];
        s.rhoEB[k] = s.rhoB[k]*(s.eB[k] + 0.5*magSqr(s.UB[k]));
    }
    return s;
}

} // namespace rhoCentral
} // namespace cpu
} // namespace brae
