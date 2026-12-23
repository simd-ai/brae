// fv_patch_field.cuh, family common:
//     patchFieldTypeNames, the factory's type table
// Included once by fv_patch_field.cuh, inside namespace brae, at its place in that file's order. It uses
// what is declared before it there and is not a header of its own: include fv_patch_field.cuh.

// ...and every one it built, by the field file it was read from and its patch: setupExprBCs refuses any it does not
// evaluate (a field it does not carry, or a file it cannot read the expressions from)
inline std::vector<std::pair<std::string, std::string>>& builtExprPatches()
{
    static std::vector<std::pair<std::string, std::string>> built;
    return built;
}

inline const std::vector<std::string>& patchFieldTypeNames()
{
    static const std::vector<std::string> names = {
        "acousticWaveTransmissive", "advective", "alphatJayatillekeWallFunction", "alphatWallFunction", "atmBoundaryLayerInletEpsilon", "atmBoundaryLayerInletK",
        "atmBoundaryLayerInletOmega", "atmBoundaryLayerInletVelocity", "atmNutkWallFunction", "calculated", "cellMotion",
        "codedFixedValue", "codedMixed", "exprFixedValue", "exprMixed", "compressible::alphatJayatillekeWallFunction", "compressible::alphatWallFunction",
        "convectiveHeatTransfer",
        "compressible::externalWallHeatFluxTemperature", "constantAlphaContactAngle", "cyclic", "cyclicACMI", "cyclicAMI",
        "cyclicPeriodicAMI", "cyclicSlip", "empty", "extrapolatedCalculated", "epsilonWallFunction", "externalWallHeatFluxTemperature", "fan", "fanPressure", "fixedEnergy", "freeSurfacePressure", "freeSurfaceVelocity",
        "fixedFluxPressure", "fixedGradient", "fixedMean", "fixedValue", "flowRateInletVelocity", "freestream",
        "freestreamPressure", "freestreamVelocity", "gradientEnergy", "inletOutlet", "kqRWallFunction", "mapped", "mixed", "mixedEnergy",
        "movingWallVelocity", "noSlip", "nutkRoughWallFunction", "nutkWallFunction", "nutLowReWallFunction",
        "nutUBlendedWallFunction", "nutUSpaldingWallFunction", "nutUWallFunction", "omegaWallFunction", "outletInlet",
        "outletPhaseMeanVelocity", "permeableAlphaPressureInletOutletVelocity", "porousBafflePressure",
        "pressureInletOutletVelocity", "prghPermeableAlphaTotalPressure", "rotatingWallVelocity", "slip",
        "surfaceNormalFixedValue", "symmetry", "symmetryPlane", "timeVaryingMappedFixedValue", "totalPressure",
        "turbulentDFSEMInlet", "turbulentDigitalFilterInlet", "turbulentInlet", "turbulentIntensityKineticEnergyInlet", "turbulentMixingLengthDissipationRateInlet",
        "turbulentMixingLengthFrequencyInlet", "uniformFixedValue", "uniformNormalFixedValue", "uniformTotalPressure",
        "variableHeightFlowRate", "variableHeightFlowRateInletVelocity", "wedge", "zeroGradient", "nonuniformTransformCyclic",
        // the generic family (U14): the first four reach the factory under their own name only in a form brae does not
        // evaluate (their constant forms arrive as their base classes, foam_field_reader.cuh finishGenericEntry)
        "uniformFixedGradient", "uniformInletOutlet", "uniformMixed", "scaledFixedValue", "fixedProfile",
        // the low-Re k wall value and the atmospheric epsilon and omega wall functions (unit WF2)
        "kLowReWallFunction", "atmEpsilonWallFunction", "atmOmegaWallFunction",
        // the pressure-driven velocity inlets (PressureFluxVelocityPatchField)
        "pressureInletVelocity", "pressureInletUniformVelocity", "pressureDirectedInletVelocity",
        "pressureDirectedInletOutletVelocity", "pressureNormalInletOutletVelocity",
        // the geometric velocity inlets (GeometricInletVelocityPatchField)
        "swirlInletVelocity", "cylindricalInletVelocity", "swirlFlowRateInletVelocity",
        // the flow-rate outlets (ScaledProfileVelocityPatchField)
        "flowRateOutletVelocity", "matchedFlowRateOutletVelocity",
        // the wall velocities of unit U12 (half B)
        "translatingWallVelocity", "partialSlip", "fixedNormalSlip", "rotatingPressureInletOutletVelocity",
        "fixedNormalInletOutletVelocity",
        "pressureInletOutletParSlipVelocity",
        // the velocity conditions whose update a driver makes, built only under a GenericUpdateScope naming them
        "fixedShearStress", "fluxCorrectedVelocity", "pressurePIDControlInletVelocity",
        // the generic family of unit gen3: the factory builds the second and third only under a GenericUpdateScope
        "fixedMeanOutletInlet", "copiedFixedValue", "directionMixed",
        // the pressure family (U11)
        "fixedFluxExtrapolatedPressure", "uniformDensityHydrostaticPressure", "rotatingTotalPressure", "plenumPressure",
        "syringePressure",
        // zeroGradient with a boundaryManipulate setValues (FixedInternalValuePatchField)
        "fixedInternalValue",
        // the velocity-based rough and atmospheric wall nuts (NutWallLawPatchField), and the tabulated one, refused by name
        "nutURoughWallFunction", "atmNutWallFunction", "atmNutUWallFunction", "nutTabulatedWallFunction",
        // the jump cyclics of unit U03 beside fan and porousBafflePressure (JumpCyclicSpec), and the two over a cyclicAMI pair
        "fixedJump", "uniformJump", "fixedJumpAMI", "uniformJumpAMI",
        // swirlFanVelocity, a vector fixedJump on U whose jump DeviceSimpleSolver and interFoam form (SwirlFanSpec)
        "swirlFanVelocity",
        // the opening baffles' wall velocity, built only under a GenericUpdateScope naming them (ActiveBaffleVelocityPatchField)
        "activeBaffleVelocity", "activePressureForceBaffleVelocity",
        // the mapped family beside `mapped` (unit U04), on U
        "mappedField", "mappedFlowRate", "outletMappedUniformInlet",
        // the thermal conditions on T (unit U09), built only where a driver recomputes them (thermalPatchesCarried);
        // externalWallHeatFluxTemperature is listed above
        "wallHeatTransfer", "lumpedMassWallTemperature", "totalFlowRateAdvectiveDiffusive", "inletOutletTotalTemperature",
        "fixedIncidentRadiation",
        "totalTemperature",
        // the P1 radiation model's conditions on G, built only while the model reads G (radiationPatchesCarried)
        "MarshakRadiation", "MarshakRadiationFixedTemperature",
        // rhoCentralFoam's own temperature jump (its BCs, librhoCentralFoam), here for rhoSimpleFoam; rhoCentralFoam builds
        // its own (rhoCentralCreateFields_cpp.cu)
        "smoluchowskiJumpT",
        // ...and its velocity slip on U, here for rhoSimpleFoam (MaxwellSlipScope); rhoCentralFoam builds its own
        "maxwellSlipU",
        // ...and the coupled ones (unit TBAF), built only under rhoSimpleFoam's default path and rhoCentralFoam's CUDA arm
        // on T (thermalCouplingCarried), and fixedRho on rhoSimpleFoam's rho (fixedRhoCarried); refused elsewhere with
        // thermalRefusal's reason
        "compressible::thermalBaffle1D<hConstSolidThermoPhysics>", "compressible::thermalBaffle1D<hPowerSolidThermoPhysics>",
        "compressible::turbulentTemperatureCoupledBaffleMixed", "compressible::turbulentTemperatureRadCoupledMixed",
        "humidityTemperatureCoupledMixed", "fixedRho",
        // ...and the Mach-number pair, built only for rhoSimpleFoam's and rhoCentralFoam's drivers (carriesOutletMachNumber,
        // carriesSupersonicFreestream; mach_number_patch_fields.cuh), refused elsewhere with thermalRefusal's reason
        "outletMachNumberPressure", "supersonicFreestream",
        // ...and its other members (unit MAP2): the mixed pair, the two internal-value types and mappedVelocityFlux on U,
        // the heat-addition inlet on T
        "mappedMixed", "mappedMixedField", "mappedFixedInternalValue", "mappedFixedPushedInternalValue",
        "mappedVelocityFlux", "outletMappedUniformInletHeatAddition",
        // interFoam's multiphase conditions of unit U10
        "prghPressure", "prghTotalPressure", "alphaFixedPressure", "phaseHydrostaticPressure", "interstitialInletVelocity",
        "dynamicAlphaContactAngle", "timeVaryingAlphaContactAngle",
    };
    return names;
}

// Listed types whose branch always refuses (the type is named so its refusal can say why, not to run it)
inline const std::vector<std::string>& patchFieldTypesAlwaysRefused()
{
    static const std::vector<std::string> names = {"compressible::externalWallHeatFluxTemperature",
                                                   "freeSurfacePressure", "freeSurfaceVelocity"};
    return names;
}

inline bool isPatchFieldTypeName(const std::string& t)
{
    const std::vector<std::string>& n = patchFieldTypeNames();
    return std::find(n.begin(), n.end(), t) != n.end();
}

// Every patch field leaves here carrying the wall-function coefficients its own entry wrote (or
// OpenFOAM's defaults), whatever its type: only the wall treatments read them, and they read them from
// the field they belong to.
