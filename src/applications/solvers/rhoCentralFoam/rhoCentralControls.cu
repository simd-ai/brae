// rhoCentralControls.cu -- the case: controls, mesh, and every start-up refusal. See the header.
#include "rhoCentralControls.cuh"
#include "fan_pressure.cuh"   // fanPressure: the fan curve and direction (collectFanPressure)

#include "foam_constants.cuh"
#include "interface/ami_interface.cuh"   // buildAMIInterfaces: a cyclicAMI side's stencil (Case::pairs)
#include "interface/acmi_area_scaling.cuh"   // buildGeometryPatchesAndAMI: a cyclicACMI's split areas (Case::pairs)
#include "compressibleRAS_cpp.cuh"
#include "dict_audit.cuh"   // ofSchemeStatement: one fvSchemes lookup for the solver and its RAS model
#include "foam_dict.cuh"
#include "foam_field_reader.cuh"
#include "frozen_bc_guard.cuh"   // refuseUseImplicit on U, p and T
#include "geometric_field.cuh"
#include "scheme_parse.cuh"
#include "start_time.cuh"
#include "thermal_coupling.cuh"   // resolveThermalPairs: the coupled thermal conditions' pairs (Case::thermal)
#include "time_instances.cuh"   // polyMesh's points instance (milestone K)
#include "wedge_patch.cuh"
#include "device_mesh.cuh"   // the limiter selectors (kVanLeerTwoByk and its kin)

#include <algorithm>
#include <cstdio>
#include <optional>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>
#include "solver_norm.cuh"   // refuseSolverNormNone

namespace brae {
namespace rhoCentral {

namespace {

constexpr scalar kSMALL = 1e-15;         // OpenFOAM's SMALL and ROOTVSMALL in double precision
constexpr scalar kROOTVSMALL = 1e-150;

[[noreturn]] void refuse(const std::string& what)
{
    throw std::runtime_error("brae rhoCentralFoam: " + what);
}

// The scheme statement OpenFOAM resolves for `key` in an fvSchemes block (compressibleRAS::ofSchemeStatement): the entry
// whose keyword IS key, else the last quoted keyword -- a regular expression to OpenFOAM -- that matches it, else
// `default`. Statement by statement: a keyword like reconstruct(rho) carries parentheses, and the comparison is on the
// whole keyword, so reconstruct(rho) never answers for reconstruct(rhoU). This used to unquote a quoted keyword and
// compare it as text, so a pattern answered nothing and a quoted name answered as if it were the name.
std::string schemeStatement(const std::string& caseDir, const std::string& block, const std::string& key)
{
    return compressibleRAS::ofSchemeStatement(caseDir, block, key);
}

// interpolate(vf, dir, "reconstruct(...)") (directionInterpolate.H) through a limitedSurfaceInterpolationScheme: the
// limiter selector device_limiter.cuh's limiterOfR takes. Scalars (rho; T's rPsi, e, c) take the NVDTVD forms, rhoU the
// NVDVTVDV `V` forms (LimitedScheme.H, makeLimitedVSurfaceInterpolationScheme); `upwind` is upwind.H's pos0 weights,
// limiter 0, on either. A scalar-form limiter named for U is LimitedScheme's limitFuncs::magSqr instantiation -- the
// limiter built from magSqr(rhoU) and its gradient -- which is not ported and is refused by name, as is every other
// scheme; limitedLinear's coefficient outside [0, 1] stops OpenFOAM (limitedLinear.H) and is refused the same way.
scalar reconstructLimiter(const std::string& stmt, const std::string& key, bool vectorField)
{
    std::string name = stmt, arg;
    const std::size_t sp = stmt.find(' ');
    if (sp != std::string::npos)
    {
        name = stmt.substr(0, sp);
        arg = stmt.substr(sp + 1);
    }
    std::string base = name;
    const bool vForm = name.size() > 1 && name.back() == 'V';
    if (vForm) base = name.substr(0, name.size() - 1);
    const char* known[] = {"vanLeer", "vanAlbada", "Minmod", "MUSCL", "SuperBee", "limitedLinear"};
    bool isKnown = false;
    for (const char* k : known) isKnown = isKnown || base == k;
    if (name == "upwind")
    {
        if (!arg.empty()) refuse("interpolationSchemes " + key + " is `" + stmt + "`: `upwind` takes no coefficient.");
        return kUpwindTwoByk;
    }
    // `linear` (kLinearReconTwoByk): OpenFOAM's plain linear interpolation of the field in both directions, on a
    // scalar and on rhoU alike -- no limiter, no gradient. It was refused, which refused every case written with the
    // density-based solvers' usual `interpolationSchemes { default linear; }`.
    if (name == "linear")
    {
        if (!arg.empty()) refuse("interpolationSchemes " + key + " is `" + stmt + "`: `linear` takes no coefficient.");
        return kLinearReconTwoByk;
    }
    if (!isKnown)
        refuse("interpolationSchemes resolves " + key + " to `" + stmt + "`; this stage ports vanLeer, vanAlbada, "
               "Minmod, MUSCL, SuperBee and limitedLinear (and their V forms on U), upwind and linear "
               "(src/finiteVolume/interpolation/surfaceInterpolation/limitedSchemes). Refusing rather than reconstruct "
               "with another scheme.");
    if (vectorField && !vForm)
        refuse("interpolationSchemes resolves " + key + " to `" + stmt + "`: on a vector, OpenFOAM's scalar-form "
               "limiter is built from magSqr(rhoU) and its gradient (LimitedScheme.H, limitFuncs::magSqr), which is not "
               "ported; the `" + base + "V` form (NVDVTVDV) is.");
    if (!vectorField && vForm)
        refuse("interpolationSchemes resolves " + key + " to `" + stmt + "`: a V scheme is defined for vectors "
               "only (makeLimitedVSurfaceInterpolationScheme); OpenFOAM refuses it on a scalar too.");
    if (base == "limitedLinear")
    {
        char* end = nullptr;
        const double k = arg.empty() ? -1.0 : std::strtod(arg.c_str(), &end);
        if (arg.empty() || *end != '\0')
            refuse("interpolationSchemes " + key + " is `" + stmt + "`: limitedLinear needs its coefficient k.");
        if (k < 0 || k > 1)
            refuse("interpolationSchemes " + key + " is `" + stmt + "`: limitedLinear's coefficient " + arg
                   + " should be >= 0 and <= 1 (limitedLinear.H, where OpenFOAM stops with the same FatalIOError).");
        return 2.0/std::max(static_cast<scalar>(k), static_cast<scalar>(1e-15));   // twoByk_ = 2.0/max(k_, SMALL)
    }
    if (!arg.empty())
        refuse("interpolationSchemes " + key + " is `" + stmt + "`: `" + name + "` takes no coefficient.");
    if (base == "vanLeer") return kVanLeerTwoByk;
    if (base == "Minmod") return kMinmodTwoByk;
    if (base == "MUSCL") return kMUSCLTwoByk;
    if (base == "SuperBee") return kSuperBeeTwoByk;
    return 0.0;   // vanAlbada
}

// The constraint patch types this stage runs: the mesh patch's type IS the patch field's (fvPatchFieldNew.C:
// a constraint patch field is built only on its own patch type, and every field the solver derives -- rho, rhoU,
// rhoE, e -- takes the constraint type there, calculatedFvPatchField or not).
bool isTransformConstraint(const std::string& t) { return t == "symmetryPlane" || t == "symmetry" || t == "wedge"; }

// the advective family on p (advectiveFvPatchField.C and the two classes derived from it): one update, its speed per
// condition -- waveTransmissive phi_b/(rho_b |Sf|) + sqrt(gamma/psi_b) (waveTransmissiveFvPatchField.C:108-138), advective
// phi_b/(rho_b |Sf|) (advectiveFvPatchField.C:151-167), acousticWaveTransmissive its constant advectiveSpeed
// (acousticWaveTransmissiveFvPatchField.C:103-107) -- at p.correctBoundaryConditions() (rhoCentralFoam.C:287), the only
// update of p's patches in the step (cs.wtFaces, deviceUpdateWaveTransmissive)
bool isAdvectiveFamily(const std::string& t)
{
    return t == "waveTransmissive" || t == "advective" || t == "acousticWaveTransmissive";
}

// rhoCentralFoam's own conditions (applications/solvers/compressible/rhoCentralFoam/BCs, built into librhoCentralFoam)
// and the nozzle boundaries milestone H ports here: not the shared factory's, built by this solver's own code
bool isRhoCentralOwnType(const std::string& field, const std::string& t)
{
    // (the factory's thermal family holds totalTemperature and smoluchowskiJumpT too, for rhoSimpleFoam; this solver
    // keeps its own, sharedThermalT below)
    return (field == "U" && t == "maxwellSlipU")
        || (field == "T" && (t == "smoluchowskiJumpT" || t == "totalTemperature"))
        || (field == "p" && isAdvectiveFamily(t));
}

// the factory's thermal conditions (isThermalPatchType) this solver takes from it: all but its own two; and the coupled
// ones of unit TBAF (isThermalCouplingType), each sampling the other patch of its baffle pair (Case::thermal,
// resolveThermalPairs)
static bool sharedThermalT(const std::string& t)
{
    return (isThermalPatchType(t)
            && t != "totalTemperature"
            && t != "smoluchowskiJumpT"
            && t != "fixedIncidentRadiation")
        || isThermalCouplingType(t);
}

// The shared factory's conditions (patchFieldTypeNames, fv_patch_field.cuh) this solver runs on U, p and T, each in
// rhoCentralFoam's update order (rhoCentralPatchUpdate.cuh): a type here is evaluated by brae's patch fields and the
// device boundary with no per-step update of its own, or by an update this solver makes where OpenFOAM's
// updateCoeffs runs. Every other factory type is refused by refusedSharedType below, with its reason.
//   fixedGradient   U, p: fixedGradientFvPatchField::evaluate, pif + gradient/deltaCoeffs, and snGrad() = gradient
//                   (fixedGradientFvPatchField.H:204-207) in sigmaDotU's fvc::snGrad(U); T: gradientEnergy on e
//                   (basicThermo.C:210-216), its gradient Cpv*snGrad(Tw) (gradientEnergyFvPatchScalarField.C:95-119)
//   mixed           U, p: mixedFvPatchField::evaluate with the file's valueFraction, refValue and refGradient;
//                   T: mixedEnergy on e (basicThermo.C:218-220, mixedEnergyFvPatchScalarField.C:103-131), and
//                   fixesValue() (mixedFvPatchField.H:197), so thermo.correct() sets e_b = HE(p_b, T_b)
//   uniformFixedValue  a constant uniformValue only (the factory refuses every other Function1): a fixedValue
//   rotatingWallVelocity, surfaceNormalFixedValue, uniformNormalFixedValue  U: a fixedValue the condition's
//                   updateCoeffs forms from the patch geometry and constant coefficients (the factory refuses a varying
//                   Function1), the same at every update on a static mesh; a file `value` stands until :232
//                   (rhoCentralCreateFields_cpp.cu)
//   flowRateInletVelocity  U, a constant volumetric rate (or rho none): the file's `value` until the first
//                   U.correctBoundaryConditions() (rhoCentralFoam.C:232), then -n*Q/gSum(magSf)
//                   (flowRateInletVelocityFvPatchVectorField.C:195-196, through :208-210 updateValues(one{})), set
//                   there by the CUDA arm; the mass form, which divides by rho_b at every update, is refused below
//   freestreamVelocity  U: mixed, valueFraction 0.5 - 0.5*(Up & nf)/mag(Up) with Up the patch's own stored value
//                   (freestreamVelocityFvPatchVectorField.C:97-109), at :232's U.correctBoundaryConditions() and again
//                   at the U corrector matrix's construction (fvMatrix's constructor updates psi's patches)
//   freestreamPressure  p: mixed, valueFraction 0.5 + 0.5*(Up & nf)/mag(Up) with Up U's patch values
//                   (freestreamPressureFvPatchScalarField.C:109-122), at :287's p.correctBoundaryConditions()
//   freestream      U: inletOutlet to freestreamValue on rhoCentralFoam's `phi` (freestreamFvPatchField.C:58, its
//                   updateCoeffs inletOutlet's), switched as inletOutlet is; a freestreamBC sub-dictionary is refused
//   translatingWallVelocity  U: a fixedValue U - n(n & U) from a constant U (the factory refuses a varying Function1)
//                   and the normals, the same at every update on a static mesh
//                   (translatingWallVelocityFvPatchVectorField.C:102-117); no `value` is read (:55-59)
//   permeableAlphaPressureInletOutletVelocity  U, `alpha none` (its default): mixed, refValue (phi/(rho_b*magSf))*n on
//                   the mass flux, valueFraction neg(phi) (pressurePermeableAlphaInletOutletVelocityFvPatchVectorField.C:
//                   140-158), at :232's U.correctBoundaryConditions() on rho_b as :288 left it; the matrix's construction
//                   repeats it on the same phi and rho_b. Set by both arms (cs.permFaces). A named `alpha`, another
//                   `rho` and a moving mesh are refused below
//   uniformDensityHydrostaticPressure  p: a fixedValue whose updateCoeffs sets pRefValue + rho*((g & Cf) -
//                   (g & pRefPoint)) (uniformDensityHydrostaticPressureFvPatchScalarField.C:126-142), the same at every
//                   update on a static mesh; a file `value` stands until :287's p.correctBoundaryConditions(), where the
//                   CUDA arm sets the formula (cs.uhFaces); a moving mesh is refused
//   syringePressure, plenumPressure  p: fixedValues whose updateCoeffs advance a state on the patch's mass flux, phi
//                   at :287 (syringePressureFvPatchScalarField.C:187-228, plenumPressureFvPatchScalarField.C:179-301),
//                   set by the CUDA arm (cs.pfState); plenumPressure without `rho`, as a mass flux needs (:213-243)
//   turbulentDFSEMInlet, turbulentDigitalFilterInlet, turbulentInlet  U: a fixedValue the file's `value` holds until
//                   the first updateCoeffs of a time index, :232's U.correctBoundaryConditions() (nothing updates U's
//                   patches before it in a step: :218's fvc::grad(U) reads them), which draws the index's value
//                   (turbulentDFSEMInletFvPatchVectorField.C:873-984, turbulentDigitalFilterInletFvPatchField.C:376-403,
//                   turbulentInletFvPatchField.C:149-189); every later update of the index keeps it. The CUDA arm draws
//                   there (TurbulentInletDraws, turbulent_inlet_draws_cpp.cuh); the host reference refuses them
//   atmBoundaryLayerInletVelocity  U: inletOutlet on `phi` whose refValue is the profile U(Cf) and whose valueFraction
//                   starts at 1 (atmBoundaryLayerInletVelocityFvPatchVectorField.C:55-79), not inletOutlet's 0: switched
//                   at :232 as inletOutlet is (:111-121), its faces starting ON (cs.bIoStartsOn). The factory refuses a
//                   profile that varies in time, so the refValue it forms once is every update's
//   outletInlet     p: inletOutlet's switch inverted, valueFraction = pos0(phi) on rhoCentralFoam's `phi`
//                   (outletInletFvPatchField.C:114-127), at :287's p.correctBoundaryConditions(); constructed with
//                   valueFraction 0 and the file's `value` (:64-85), as inletOutlet is, and switched where inletOutlet's
//                   p faces are (switchInletOutlet; the device's oioMask, deviceUpdateInletOutlet)
//   codedFixedValue, codedMixed  U and p: the compiled snippet at every updateCoeffs and evaluate, through OpenFOAM's
//                   redirected patch (codedFixedValueFvPatchField.C:277-313, codedMixedFvPatchField.C:272-311); the CUDA
//                   arm runs them at :232's U.correctBoundaryConditions(), the U matrix's construction and its solve's
//                   evaluate, and :287's p.correctBoundaryConditions() (Case::codedPatches)
//   exprFixedValue, exprMixed  p: the expressions at every updateCoeffs (exprFixedValueFvPatchField.C:187-223,
//                   exprMixedFvPatchField.C:285-383), at :287 (Case::exprPatches)
//   the U conditions whose updateCoeffs read rhoCentralFoam's mass flux phi (:195), the registered rho's patch values or
//   U's cells (isFluxDrivenU): each keeps the file's `value` until :232's U.correctBoundaryConditions(), which updates and
//   evaluates it; the U matrix's construction updates it again on the same phi, rho_b and cells (the same values); the
//   solve's U.correctBoundaryConditions() evaluates it on the new cells (rhoCentralStep.cu, updateFluxDrivenU)
//   outletMachNumberPressure  p: a fixedValue whose updateCoeffs sets it from the patch's mean Mach number, p.oldTime()'s,
//                   U's (relaxed with U.oldTime()'s), thermo.gamma()'s and rho's patch values
//                   (outletMachNumberPressureFvPatchScalarField.C:142-242), at :287's p.correctBoundaryConditions(), set by
//                   the CUDA arm (Case::ompP); a file `value` stands until then
//   supersonicFreestream  U: a mixed whose updateCoeffs sets refValue and valueFraction from p's, thermo:psi's and T's
//                   patch values and the cells (supersonicFreestreamFvPatchVectorField.C:155-285), at :232's
//                   U.correctBoundaryConditions(); the U matrix's construction repeats it on the same cells and patch
//                   values. Set by the CUDA arm (Case::ssfU)
//   partialSlip, fixedNormalSlip  U: transform conditions evaluated from the cells at every evaluate
//                   (partialSlipFvPatchField.C:160-184, fixedNormalSlipFvPatchField.C:148-168), carried by the shared
//                   boundary's slip descriptor (symMask 2, transformSlipComponents) refreshed from the cells before each
//                   evaluate and at the U matrix's construction (rhoCentralStep.cu, refreshSlipDescriptors)
//   rotatingPressureInletOutletVelocity  U: pressureInletOutletVelocity (directionMixed, valueFraction neg(phi)(I - n n),
//                   pressureInletOutletVelocityFvPatchVectorField.C:170-184) whose refValue is the tangential part of
//                   -omega ^ (Cf - axisHat (axisHat & Cf)), formed at construction from a constant omega
//                   (rotatingPressureInletOutletVelocityFvPatchVectorField.C:37-50, :92-94): the shared piov update's
//                   directionMixed form with its piovRef, switched on rhoCentralFoam's mass flux as piov is (cs.piovU)
//   fluxCorrectedVelocity  U: zeroGradient whose evaluate replaces the normal component with n*phi/(rho_b magSf) under
//                   rhoCentralFoam's mass flux (fluxCorrectedVelocityFvPatchVectorField.C:90-121): at :232's
//                   U.correctBoundaryConditions() and at the viscous solve's, on the cells as they stand (the CUDA arm's
//                   evaluateFluxCorrectedU); its snGrad and matrix coefficients are zeroGradient's
//   fixedShearStress  U: a fixedValue tauHat*(tauHat & (tau0/(deltaCoeffs nuEff_b) + U_c)) at every updateCoeffs
//                   (fixedShearStressFvPatchVectorField.C:99-126), nuEff_b = nut_b + mu_b/rho_b of the compressible model
//                   (CompressibleTurbulenceModel.H:127-131, RASModel.H:250, laminarModel.C:228-234): at :232 and at the
//                   viscous U matrix's construction (the CUDA arm's updateFixedShearStressU)
//   pressurePIDControlInletVelocity  U: a fixedValue the PID controller sets at every updateCoeffs on the drop between
//                   two face zones, its rho gSum(rho_b magSf)/gSum(magSf) under rhoCentralFoam's mass flux
//                   (pressurePIDControlInletVelocityFvPatchVectorField.C:211-332): at :232 and at the viscous U matrix's
//                   construction, the controller's state rolled once a time index (the CUDA arm's updatePIDControlU)
//   fixedMeanOutletInlet  T: outletInlet (valueFraction pos0(phi), outletInletFvPatchField.C:113-127) switched where T's
//                   inletOutlet faces are, its refValue the cells' T held to the area-weighted mean at each Tw.evaluate()
//                   (fixedMeanOutletInletFvPatchField.C:107-136), as fixedMean's (Case::fmT, the CUDA arm's
//                   updateFixedMeanT); mixedEnergy on e (fixesValue(), basicThermo.C:218-220)
//   activeBaffleVelocity, activePressureForceBaffleVelocity  U: zero on a wall whose faces a cyclic pair shares, and an
//                   open fraction moved at the first updateCoeffs of a time index, :232's U.correctBoundaryConditions()
//                   (activeBaffleVelocityFvPatchVectorField.C:214-289,
//                   activePressureForceBaffleVelocityFvPatchVectorField.C:242-367), on the registered p's cells, which
//                   :284-286 of the step before set to rho/psi; the wall's and the pair's areas split by it into the
//                   mesh's own, which every later read in the step sees. Set by the CUDA arm (rhoCentralStep.cu,
//                   updateActiveBaffles); refused below on a moving mesh, under LTS, RAS or a cyclicACMI, and with a p
//                   or T condition on the wall that is not one of the plain five
bool isFluxDrivenU(const std::string& t)
{
    return t == "pressureInletVelocity" || t == "pressureInletUniformVelocity" || t == "pressureDirectedInletVelocity"
        || t == "pressureDirectedInletOutletVelocity" || t == "pressureNormalInletOutletVelocity"
        || t == "pressureInletOutletParSlipVelocity" || t == "flowRateOutletVelocity"
        || t == "matchedFlowRateOutletVelocity" || t == "cylindricalInletVelocity" || t == "swirlInletVelocity"
        || t == "swirlFlowRateInletVelocity" || t == "fixedNormalInletOutletVelocity";
}

// the mapped family as this solver runs it on U (rhoCentralMappedBCs.cuh)
bool isMappedFamilyU(const std::string& t)
{
    return t == "mapped" || t == "mappedField" || t == "mappedFlowRate" || t == "outletMappedUniformInlet"
        || t == "mappedMixed" || t == "mappedMixedField" || t == "mappedFixedInternalValue"
        || t == "mappedFixedPushedInternalValue" || t == "mappedVelocityFlux" || t == "timeVaryingMappedFixedValue";
}

// the U conditions the factory builds under rhoCentralFoam's GenericUpdateScope (rhoCentralCreateFields_cpp.cu), each
// updated by the CUDA arm (above)
bool isGenericUpdateU(const std::string& t)
{
    return t == "rotatingPressureInletOutletVelocity" || t == "fluxCorrectedVelocity" || t == "fixedShearStress"
        || t == "pressurePIDControlInletVelocity"
        || t == "activeBaffleVelocity" || t == "activePressureForceBaffleVelocity";
}

bool isAcceptedSharedType(const std::string& field, const std::string& t)
{
    if (field == "U" && t == "translatingWallVelocity") return true;
    if ((field == "U" || field == "p") && (t == "codedFixedValue" || t == "codedMixed")) return true;
    if (field == "p" && (t == "exprFixedValue" || t == "exprMixed")) return true;
    if (t == "zeroGradient" || t == "fixedValue" || t == "slip" || t == "inletOutlet") return true;
    if (t == "fixedGradient" || t == "mixed" || t == "uniformFixedValue") return true;
    // the thermal conditions of T (thermal_patch_fields.cuh; totalTemperature is this solver's own, above), recomputed by
    // the CUDA arm at :265's e.correctBoundaryConditions() and at the e matrix's construction (updateThermalPatches);
    // the coupled ones there too, each on the other side of its pair as it stands at that point
    if (field == "T" && sharedThermalT(t)) return true;
    // fixedMean on T: fixedEnergy on e (fixesValue), its updateCoeffs the cells' T scaled or shifted to the mean at each
    // Tw.evaluate() (fixedMeanFvPatchField.C:99-127), made by the CUDA arm at :265 and at the e matrix's construction
    // (rhoCentralStep.cu, updateFixedMeanT); the host reference refuses it
    if (field == "T" && t == "fixedMean") return true;
    // the mapped family on U and the heat-addition inlet on T, updated by the CUDA arm where rhoCentralFoam updates
    // their patches (rhoCentralMappedBCs.cuh): U's at :232 and at the viscous U matrix's construction, T's inside
    // fixedEnergy's Tw.evaluate() at :265 and at the e matrix's construction; the host reference refuses them
    if (field == "U" && isMappedFamilyU(t)) return true;
    if (field == "T" && t == "outletMappedUniformInletHeatAddition") return true;
    if (field == "T" && t == "fixedMeanOutletInlet") return true;
    // the velocity conditions the CUDA arm updates at rhoCentralFoam's update points (above); the host reference refuses
    // them (deviceOnlyU)
    if (field == "U" && isGenericUpdateU(t)) return true;
    if (field == "U")
        return t == "noSlip" || t == "movingWallVelocity" || t == "pressureInletOutletVelocity"
            || t == "rotatingWallVelocity" || t == "surfaceNormalFixedValue" || t == "uniformNormalFixedValue"
            || t == "flowRateInletVelocity" || t == "freestreamVelocity" || t == "freestream"
            // permeableAlphaPressureInletOutletVelocity without `alpha`: a mixed on the mass flux, refValue
            // (phi/(rho_b*magSf))*n, valueFraction neg(phi) at every updateCoeffs (pressurePermeableAlphaInletOutlet
            // VelocityFvPatchVectorField.C:135-158), set by both arms at :232 (cs.permFaces); a named `alpha` refused
            || t == "permeableAlphaPressureInletOutletVelocity"
            // directionMixed: refValue, refGradient and valueFraction fixed at construction, no updateCoeffs of its own
            // (directionMixedFvPatchField.C:73-87); every U.correctBoundaryConditions() only evaluates it, which the shared
            // boundary does per component (deviceVectorBoundaryArrays, a 0/1 diagonal valueFraction)
            || t == "directionMixed"
            || t == "turbulentDFSEMInlet" || t == "turbulentDigitalFilterInlet" || t == "turbulentInlet"
            || t == "atmBoundaryLayerInletVelocity" || isFluxDrivenU(t) || t == "partialSlip" || t == "fixedNormalSlip"
            || t == "supersonicFreestream";
    if (field == "p")
        return t == "totalPressure" || t == "freestreamPressure" || t == "uniformDensityHydrostaticPressure"
            || t == "uniformTotalPressure" || t == "rotatingTotalPressure" || t == "syringePressure"
            || t == "plenumPressure" || t == "outletInlet" || t == "fanPressure" || t == "outletMachNumberPressure";
    return false;
}

// Why a shared-factory type is not run on U, p or T here. Each of these needs an update OpenFOAM makes at every
// updateCoeffs that rhoCentralFoam's step does not make yet, or belongs to another field or solver; the factory would
// otherwise build it from its file `value` and hold it there (frozen_bc_guard.cuh's defect).
std::string refusedSharedType(const std::string& t)
{
    const struct { const char* type; const char* why; } table[] = {
        {"advective", "its refValue and valueFraction from the old-time patch values and the flux at every updateCoeffs "
                      "(advectiveFvPatchField.C:171-319); this solver makes that update on p only, at "
                      "p.correctBoundaryConditions() (rhoCentralFoam.C:287), the one update of p's patches in its step"},
        {"acousticWaveTransmissive", "advective's update with a constant speed (acousticWaveTransmissiveFvPatchField.C:"
                                     "103-107), which this solver makes on p only, at p.correctBoundaryConditions() "
                                     "(rhoCentralFoam.C:287)"},
        {"fixedIncidentRadiation", "its gradient reads the radiation model's emissivity (lookupObject<radiationModel>"
                                   "(\"radiationProperties\"), fixedIncidentRadiationFvPatchScalarField.C:154-160), and "
                                   "rhoCentralFoam.C constructs no radiation model and no fvOptions, so OpenFOAM's lookup "
                                   "fails; brae carries the condition on rhoSimpleFoam"},
        {"calculated", "a primary field's calculated patch keeps whatever is assigned to it, and nothing in "
                       "rhoCentralFoam.C assigns U, p or T patches; its thermo.correct() branch is not verified"},
        {"extrapolatedCalculated", "not verified in rhoCentralFoam's update order on U, p or T"},
        // only T reaches these two: U and p run them (isAcceptedSharedType)
        {"codedFixedValue", "on T the snippet runs inside the energy's update, Tw.evaluate() in fixedEnergy's updateCoeffs "
                            "(fixedEnergyFvPatchScalarField.C:95-108) at e.correctBoundaryConditions() and the e "
                            "matrix's construction, which this port does not wire; it runs the condition on U and p"},
        {"codedMixed", "on T the snippet runs inside the energy's update, Tw.evaluate() in mixedEnergy's updateCoeffs "
                       "(mixedEnergyFvPatchScalarField.C:103-118) at e.correctBoundaryConditions() and the e matrix's "
                       "construction, which this port does not wire; it runs the condition on U and p"},
        // ...and U or T these two: p runs them
        {"exprFixedValue", "the expressions are evaluated at every updateCoeffs (exprFixedValueFvPatchField.C:187-223) by "
                           "brae's patch-expression evaluator, which returns scalars (patchExprFunction1.cuh), so not on "
                           "U; on T inside the energy's update (fixedEnergyFvPatchScalarField.C:95-108), which this port "
                           "does not wire. It runs the condition on p"},
        {"exprMixed", "the expressions are evaluated at every updateCoeffs (exprMixedFvPatchField.C:285-383) by brae's "
                      "patch-expression evaluator, which returns scalars (patchExprFunction1.cuh), so not on U; on T "
                      "inside the energy's update (mixedEnergyFvPatchScalarField.C:103-118), which this port does not "
                      "wire. It runs the condition on p"},
        {"fixedFluxPressure", "its gradient is set by constrainPressure, which rhoCentralFoam (no pressure equation) "
                              "never calls; brae's class refuses at assembly on such a driver"},
        {"fixedFluxExtrapolatedPressure", "fixedFluxPressure's gradient (its base class, fixedFluxExtrapolatedPressure"
                                          "FvPatchScalarField.H), set by constrainPressure, which rhoCentralFoam (no "
                                          "pressure equation) never calls"},
        {"fixedMean", "this solver runs it on T, at fixedEnergy's Tw.evaluate() (the CUDA arm's updateFixedMeanT); on "
                      "p or U the mean re-imposed on the cells at every updateCoeffs (fixedMeanFvPatchField.C:99-127) "
                      "would be an update this solver does not make there"},
        // The mapped family (unit MAP2) runs on U and the heat-addition inlet on T (isAcceptedSharedType,
        // rhoCentralMappedBCs.cuh). On another field each would be updated where that field's patches are, p's at :287 or
        // T's inside fixedEnergy's Tw.evaluate() at :265, which this port does not wire; the shared factory builds them on
        // U (and the heat-addition inlet on T) only
        {"mapped", "this solver runs it on U only (rhoCentralMappedBCs.cuh); on p or T its update "
                   "(mappedFixedValueFvPatchField.C:114-135) would be made at p.correctBoundaryConditions() (:287) or "
                   "inside fixedEnergy's Tw.evaluate() (:265), which this port does not wire"},
        {"mappedField", "this solver runs it on U only (rhoCentralMappedBCs.cuh); on p or T its update "
                        "(mappedFieldFvPatchField.C:167-187) would be made where that field's patches update, which this "
                        "port does not wire"},
        {"mappedFlowRate", "a velocity condition (mappedFlowRateFvPatchVectorField), which this solver runs on U "
                           "(rhoCentralMappedBCs.cuh)"},
        {"outletMappedUniformInlet", "this solver runs it on U only (rhoCentralMappedBCs.cuh); on p or T its update "
                                     "(outletMappedUniformInletFvPatchField.C:291-419) would be made where that field's "
                                     "patches update, which this port does not wire"},
        {"mappedMixed", "this solver runs it on U only (rhoCentralMappedBCs.cuh); on p or T its update "
                        "(mappedMixedFvPatchField.C:178-215) would be made where that field's patches update, which this "
                        "port does not wire"},
        {"mappedMixedField", "this solver runs it on U only (rhoCentralMappedBCs.cuh); on p or T its update "
                             "(mappedMixedFieldFvPatchField.C:136-173) would be made where that field's patches update, "
                             "which this port does not wire"},
        {"mappedFixedInternalValue", "this solver runs it on U only (rhoCentralMappedBCs.cuh); on p or T its update and "
                                     "its write into the patch's cells (mappedFixedInternalValueFvPatchField.C:98-184) "
                                     "would be made where that field's patches update, which this port does not wire"},
        {"mappedFixedPushedInternalValue", "this solver runs it on U only (rhoCentralMappedBCs.cuh); on p or T its update "
                                           "and its write into the patch's cells (mappedFixedPushedInternalValue"
                                           "FvPatchField.C:98-111) would be made where that field's patches update, which "
                                           "this port does not wire"},
        {"mappedVelocityFlux", "a velocity condition (mappedVelocityFluxFixedValueFvPatchField), which this solver runs "
                               "on U (rhoCentralMappedBCs.cuh)"},
        {"outletMappedUniformInletHeatAddition", "a temperature condition (thermoTools), which this solver runs on T "
                                                 "(rhoCentralMappedBCs.cuh)"},
        {"fixedMeanOutletInlet", "this solver runs it on T, at mixedEnergy's Tw.evaluate() (the CUDA arm's "
                                 "updateFixedMeanT); on U or p its refValue, the cells' values held to an area-weighted "
                                 "mean at every updateCoeffs (fixedMeanOutletInletFvPatchField.C:107-136), would be an "
                                 "update this solver does not make there"},
        {"copiedFixedValue", "a copy of another field's patch values at every updateCoeffs "
                             "(copiedFixedValueFvPatchScalarField.C:95-108), which this solver makes on k only, in the RAS "
                             "closure's k equation (compressibleRAS_cpp.cu)"},
        {"outletInlet", "this solver switches it on p only (isAcceptedSharedType); on U the start of its faces before "
                        ":218's fvc::grad(U), and on T the mixedEnergy blend on e, are inletOutlet's alone"},
        {"timeVaryingMappedFixedValue", "this solver runs it on U only (rhoCentralMappedBCs.cuh); on p or T the "
                                        "boundary data interpolated in the run's time at every updateCoeffs "
                                        "(timeVaryingMappedFixedValueFvPatchField.C:171-190) would be made where that "
                                        "field's patches update, which this port does not wire"},
        // partialSlip and fixedNormalSlip run on U (isAcceptedSharedType); on a scalar they are transforms of p or T whose
        // energy and pressure boundaries this solver does not form
        {"partialSlip", "this solver runs it on U, the slip descriptor of the shared boundary; on p or T it would be a "
                        "transform of that field (partialSlipFvPatchField.C:160-184), which neither the energy "
                        "boundary (basicThermo.C:198-233) nor :287's p update carries here"},
        {"fixedNormalSlip", "this solver runs it on U, the slip descriptor of the shared boundary; on p or T it would be "
                            "a transform of that field (fixedNormalSlipFvPatchField.C:148-168), which neither the energy "
                            "boundary nor :287's p update carries here"},
    };
    for (const auto& e : table)
        if (t == e.type) return e.why;
    // the factory's other types, by the field or solver they belong to
    const char* turbulence[] = {
        "alphatJayatillekeWallFunction", "alphatWallFunction", "compressible::alphatJayatillekeWallFunction",
        "compressible::alphatWallFunction", "atmBoundaryLayerInletEpsilon", "atmBoundaryLayerInletK",
        "atmBoundaryLayerInletOmega", "atmNutkWallFunction", "epsilonWallFunction", "kqRWallFunction",
        "nutkRoughWallFunction", "nutkWallFunction", "nutLowReWallFunction", "nutUBlendedWallFunction",
        "nutUSpaldingWallFunction", "nutUWallFunction", "omegaWallFunction", "turbulentIntensityKineticEnergyInlet",
        "turbulentMixingLengthDissipationRateInlet", "turbulentMixingLengthFrequencyInlet"};
    for (const char* n : turbulence)
        if (t == n) return "a turbulence field's condition (k, epsilon, omega, nut or alphat), read with the RAS model "
                           "(compressibleRAS::readCase), not one of U, p or T";
    const char* multiphase[] = {
        "constantAlphaContactAngle", "outletPhaseMeanVelocity", "prghPermeableAlphaTotalPressure",
        "variableHeightFlowRate", "variableHeightFlowRateInletVelocity", "freeSurfacePressure", "freeSurfaceVelocity",
        "prghPressure", "prghTotalPressure", "alphaFixedPressure", "phaseHydrostaticPressure", "interstitialInletVelocity",
        "dynamicAlphaContactAngle", "timeVaryingAlphaContactAngle"};
    for (const char* n : multiphase)
        if (t == n) return "a condition of a phase fraction or p_rgh solver (interFoam's family), with no meaning in a "
                           "single-phase psi thermo";
    if (t == "fixedEnergy" || t == "gradientEnergy" || t == "mixedEnergy")
        return "the energy field's own condition, which basicThermo derives from T's (basicThermo.C:198-233); written "
               "on T it is not a temperature condition";
    if (t == "compressible::externalWallHeatFluxTemperature")
        return "a spelling OpenFOAM v2412 does not register (its type is externalWallHeatFluxTemperature)";
    if (isThermalPatchType(t))
        return "a temperature condition (thermoTools; totalTemperature, finiteVolume), which this solver carries on T only";
    if (isThermalCouplingType(t))
        return "a temperature condition coupled across a baffle pair (thermoTools), which this solver carries on T only";
    if (!thermalRefusal(t).empty())
        return thermalRefusal(t);
    if (t == "cellMotion")
        return "a mesh-motion solver's cellMotionU condition, not one of U, p or T";
    // the coupled family: the pair's own field type is accepted on its own mesh patch (checkPatchFieldTypes), and a
    // fixedJump or uniformJump on T across a cyclic, fixedJumpAMI or uniformJumpAMI on T across a cyclicAMI; what is
    // left is refused with its reason
    const char* coupled[] = {
        "cyclic", "cyclicACMI", "cyclicAMI", "cyclicPeriodicAMI", "cyclicSlip", "nonuniformTransformCyclic"};
    for (const char* n : coupled)
        if (t == n) return "a coupled patch's own field type, which OpenFOAM constructs only on a mesh patch of that "
                           "type (cyclicFvPatchField.C:60-68, cyclicAMIFvPatchField.C:64-73)";
    if (t == "fan")
        return "a jump across a cyclic pair formed from the flux at every update, which this solver carries on T (e's "
               "energyJump, basicThermo.C:222-225) and on p's patch values across a cyclic (the pair's p_b at "
               "rhoCentralFoam.C:287, which swirlFanVelocity reads); rhoCentralFoam builds p from rho/psi "
               "(rhoCentralFoam.C:284-288) and interpolates rho, rhoU, rPsi and e (:101-112), so a jump on U never "
               "reaches its fluxes";
    if (t == "porousBafflePressure")
        return "a jump across a cyclic pair formed from the flux at every update, which this solver carries on T only "
               "(e's energyJump, basicThermo.C:222-225); rhoCentralFoam builds p from rho/psi (rhoCentralFoam.C:284-288) "
               "and interpolates rho, rhoU, rPsi and e (:101-112), so a jump on p or U never reaches its fluxes";
    if (t == "swirlFanVelocity")
        return "a velocity jump across a cyclic pair from the pressure difference across it, which this solver carries "
               "on U across a cyclic only (swirlFanVelocityFvPatchField.H: a fixedJump of a velocity, on a cyclic)";
    if (t == "fixedJump" || t == "uniformJump")
        return "a jump across a cyclic pair, which this solver carries on T only (e's energyJump, basicThermo.C:222-224); "
               "rhoCentralFoam builds p from rho/psi (rhoCentralFoam.C:285-288) and interpolates rho, rhoU, rPsi and e "
               "(:101-112), so a jump on p or U is not ported";
    if (t == "fixedJumpAMI" || t == "uniformJumpAMI")
        return "a jump across a cyclicAMI pair, which this solver carries on T across a cyclicAMI only (e's energyJumpAMI, "
               "basicThermo.C:226-229); rhoCentralFoam builds p from rho/psi (rhoCentralFoam.C:285-288) and interpolates "
               "rho, rhoU, rPsi and e (:101-112), so a jump on p or U is not ported";
    return std::string();
}

// Every patch of one field must name a condition this solver runs on it: one of the shared factory's it has verified
// (isAcceptedSharedType), or one of its own (isRhoCentralOwnType). A factory type with a known reason is refused with
// it; any other is refused as not verified in this solver's order. The evaluation itself is brae's patch-field classes
// (fv_patch_field.cuh) through PatchFields. Returns the types, patch by patch.
template <typename T>
std::vector<std::string> checkPatchFieldTypes(const FieldData<T>& fd, const std::vector<FvPatch>& patches,
                                              const std::string& field)
{
    std::vector<std::string> types;
    for (std::size_t pi = 0; pi < patches.size(); ++pi)
    {
        const FvPatch& p = patches[pi];
        const PatchFieldData<T>* d = findPatchEntry(fd, p);
        const std::string type = d ? d->type : (p.type == "empty" ? std::string("empty") : std::string());
        if (type.empty())
            refuse("no boundaryField entry for patch '" + p.name + "' in " + field + ".");
        // a coupled mesh patch (a translational cyclic, rhoCentralControls.cu's mesh check): its field is the patch's
        // own constraint type, cyclicFvPatchField under the name the boundary file gives (cyclicSlipFvPatchField.H:71-78,
        // nonuniformTransformCyclicFvPatchField.H:62-69). Of the jumps on the pair, fixedJump and uniformJump on T across a
        // cyclic and fixedJumpAMI and uniformJumpAMI on T across a cyclicAMI (Case::tJumps); every other is refused with
        // its reason (refusedSharedType)
        if (isCoupledInterfaceType(p.type))
        {
            const std::string own = p.meshType.empty() ? p.type : p.meshType;
            // a cyclicPeriodicAMI patch's fields are cyclicAMI's: its fvPatch is a cyclicAMIFvPatch (cyclicAMIFvPatch.C:
            // 41-48) and no fvPatchField takes the polyPatch's own name
            const bool amiField = own == "cyclicPeriodicAMI" && type == "cyclicAMI";
            // ...and fixedJumpAMI and uniformJumpAMI on T across a cyclicAMI (their patch field refCasts the patch to a
            // cyclicAMIFvPatch, jumpCyclicAMIFvPatchField.H: a cyclicPeriodicAMI's is one, but its jump is not ported here),
            // and fan and porousBafflePressure on T across a cyclic, the jump formed from the pair's mass flux
            const bool tJump = field == "T"
                            && ((own == "cyclic"
                                 && (type == "fixedJump" || type == "uniformJump" || type == "fan"
                                     || type == "porousBafflePressure"))
                                || (own == "cyclicAMI" && (type == "fixedJumpAMI" || type == "uniformJumpAMI")));
            // ...and fan on p and swirlFanVelocity on U across a cyclic (Case::pairFans, Case::swirls): the fan's p_b
            // on the pair, which the swirl's deltaP reads (swirlFanVelocityFvPatchField.C:45-53)
            const bool pFan = field == "p" && own == "cyclic" && type == "fan";
            const bool uSwirl = field == "U" && own == "cyclic" && type == "swirlFanVelocity";
            if (type == own || amiField || tJump || pFan || uSwirl)
            {
                types.push_back(type);
                continue;
            }
            std::string why = refusedSharedType(type);
            if (why.empty())
                why = "OpenFOAM's field on a coupled patch is the patch's own constraint type or a condition derived "
                      "from it";
            refuse(field + " patch '" + p.name + "' is `" + type + "` on a mesh patch of type `" + own + "`: " + why
                   + ".");
        }
        if (type == "empty" || isTransformConstraint(type) || isTransformConstraint(p.type) || p.type == "empty")
        {
            // OpenFOAM: symmetryPlaneFvPatchField.C:44-58 (and symmetry's, wedge's, empty's) refuse a constraint
            // field on another patch type; GeometricBoundaryField refuses a non-constraint field on a constraint patch
            if (type != p.type)
                refuse(field + " patch '" + p.name + "' is `" + type + "` on a mesh patch of type `" + p.type
                       + "`; OpenFOAM requires the two to be the same for empty, symmetryPlane, symmetry and wedge.");
        }
        else if (!isAcceptedSharedType(field, type) && !isRhoCentralOwnType(field, type))
        {
            const std::string w = field + " patch '" + p.name + "' is `" + type + "`";
            if (!isPatchFieldTypeName(type))
                refuse(w + ", which brae's shared patch-field factory does not build (fv_patch_field.cuh, "
                       "patchFieldTypeNames) and which is not one of rhoCentralFoam's own conditions. Refusing rather "
                       "than run the patch as something else.");
            std::string why = refusedSharedType(type);
            for (const char* other : {"U", "p", "T"})
                if (why.empty() && (isAcceptedSharedType(other, type) || isRhoCentralOwnType(other, type)))
                    why = std::string("this solver runs it on ") + other + " only, the field OpenFOAM's class is for";
            refuse(w + ". The shared factory builds it, but rhoCentralFoam does not run it on " + field + ": "
                   + (why.empty() ? std::string("a type added to the factory after this solver's list was "
                                                "written, not yet verified in its update order (rhoCentralControls.cu, "
                                                "refusedSharedType)")
                                  : why)
                   + ". Refusing rather than hold the patch at its file value.");
        }
        // the nozzle boundaries (milestone H): the forms ported, everything else of theirs refused by name
        // uniformTotalPressure and rotatingTotalPressure are totalPressure with p0(t) or a rotation (U11): its checks
        const bool totalFamily = type == "totalPressure" || type == "uniformTotalPressure"
                              || type == "rotatingTotalPressure" || type == "fanPressure";
        if (totalFamily || type == "totalTemperature" || type == "waveTransmissive")
        {
            const std::string w = field + " patch '" + p.name + "' is `" + type + "`";
            // totalPressure: the psi form (milestone H) or, with psi none, the rho form on rhoCentralFoam's rho
            // (milestone K, movingCone: p0 - 0.5*rho_b*neg(phi)*|U_b|^2); the incompressible form (rho none) refused
            const bool rhoForm = totalFamily && d->psiName == "none" && d->flowRateRhoName == "rho";
            if (d->psiName != "thermo:psi" && !rhoForm)
                refuse(w + " with psi `" + d->psiName + "`" + (totalFamily ? " and rho `" +
                       d->flowRateRhoName + "`" : std::string()) + ". This stage ports " + (totalFamily
                       ? "the isentropic form on rhoCentralFoam's thermo:psi and the rho form on its rho "
                         "(totalPressureFvPatchScalarField.C); the incompressible form is not ported"
                       : "the form on rhoCentralFoam's thermo:psi (its only form)") + ".");
            if (d->phiName != "phi")
                refuse(w + " on `phi " + d->phiName + "`; this stage switches on rhoCentralFoam's mass flux `phi`.");
            if (type != "waveTransmissive" && type != "uniformTotalPressure"
                && !(d->hasInletValue && !d->totalRefKey.empty()))
                refuse(w + " without its `" + std::string(totalFamily ? "p0" : "T0") + "` (OpenFOAM "
                       "requires it).");
            // uniformTotalPressure's p0 is a Function1 (uniformTotalPressureFvPatchScalarField.C:68): the reader's
            // constant or table, else its named refusal
            // with psi named, gamma is required (totalPressureFvPatchScalarField.C:66, uniformTotalPressureFvPatchScalar
            // Field.C:67, dict.get): the reader's default 1 would run the linearised form in place of the case's gas
            if (totalFamily && d->psiName != "none" && !d->gammaGiven)
                refuse(w + " with psi `" + d->psiName + "` and no `gamma`, which OpenFOAM then requires "
                       "(totalPressureFvPatchScalarField.C:66).");
            if (type == "uniformTotalPressure" && (!d->hasP0 || !d->unsupportedFunction1.empty()))
                refuse(w + " whose p0 is " + (d->hasP0 ? "a `" + d->unsupportedFunction1 + "` Function1, which brae "
                       "does not evaluate" : std::string("missing (OpenFOAM requires it)")) + ".");
            if (type == "waveTransmissive")
            {
                if (!d->advFieldName.empty() && d->advFieldName != "p")
                    refuse(w + " on field `" + d->advFieldName + "`; this stage ports waveTransmissive on p.");
                // gamma is required (waveTransmissiveFvPatchField.C:77, dict.get): the reader's default 1 would stand in
                // for the case's gas
                if (!d->gammaGiven)
                    refuse(w + " without `gamma`, which OpenFOAM requires (waveTransmissiveFvPatchField.C:77).");
            }
        }
        // the advective family's own entries (advectiveFvPatchField.C:77-115, read by all three): rho where phi is a mass
        // flux (:156-162; acousticWaveTransmissive reads no flux, acousticWaveTransmissiveFvPatchField.C:103-107), lInf
        // with its required fieldInf and not negative (:101-114), and the `value` this solver starts the patch from
        // (rhoCentralCreateFields_cpp.cu, asBuilt), where OpenFOAM without one extrapolates the cells (:91-95)
        if (isAdvectiveFamily(type) && field == "p")
        {
            const std::string w = field + " patch '" + p.name + "' is `" + type + "`";
            if (type != "acousticWaveTransmissive" && d->phiName != "phi")
                refuse(w + " on `phi " + d->phiName + "`; this stage reads rhoCentralFoam's mass flux `phi`.");
            if (type != "acousticWaveTransmissive" && d->flowRateRhoName != "rho")
                refuse(w + " with rho `" + d->flowRateRhoName + "`; this stage divides phi by rhoCentralFoam's rho.");
            if (type == "acousticWaveTransmissive" && !d->hasAdvSpeed)
                refuse(w + " without `advectiveSpeed`, which OpenFOAM requires "
                       "(acousticWaveTransmissiveFvPatchField.C:73).");
            const bool hasLInf = d->advLInf > -1e299;
            if (hasLInf && !d->hasAdvFieldInf)
                refuse(w + " with lInf and no fieldInf (advectiveFvPatchField.C:101-103 requires fieldInf with lInf).");
            if (hasLInf && d->advLInf < 0)
                refuse(w + " with lInf < 0, which OpenFOAM stops on (\"unphysical lInf specified (lInf < 0)\", "
                       "advectiveFvPatchField.C:105-113).");
            if (!d->hasValue)
                refuse(w + " without `value`. OpenFOAM then starts the patch from its cells (extrapolateInternal, "
                       "advectiveFvPatchField.C:91-95); this solver starts it from the written value only.");
        }
        if (type == "outletInlet")
        {
            // outletInletFvPatchField.C:64-85: refValue from the mandatory `outletValue` (the factory requires it); the
            // switch reads the surfaceScalarField its `phi` entry names, as inletOutlet's does
            if (d->phiName != "phi")
                refuse(field + " patch '" + p.name + "' is `outletInlet` on `phi " + d->phiName + "`. This stage "
                       "switches it on rhoCentralFoam's mass flux `phi` (rhoCentralFoam.C:195) only.");
        }
        if (type == "inletOutlet" || type == "freestream")
        {
            // inletOutletFvPatchField.C:59-83: refValue from the mandatory `inletValue` (freestream's `freestreamValue`,
            // freestreamFvPatchField.C:58-70); the switch reads the surfaceScalarField its `phi` entry names (default
            // phi), the mass flux of rhoCentralFoam.C:195. Any other name would look up another registered field (phiEp
            // is one during the energy solve): not ported. A freestreamBC stands in for freestreamValue (freestreamFvPatch
            // Field.C:59-82): the factory builds it (makeFreestreamBC), and refuses there what it does not evaluate
            const bool fromSub = type == "freestream" && d->hasFreestreamBC;
            if (!d->hasInletValue && !fromSub)
                refuse(field + " patch '" + p.name + "' is `" + type + "` without `"
                       + (type == "freestream" ? "freestreamValue" : "inletValue") + "`; OpenFOAM requires it "
                       "(inletOutletFvPatchField.C, freestreamFvPatchField.C).");
            if (d->phiName != "phi")
                refuse(field + " patch '" + p.name + "' is `" + type + "` on `phi " + d->phiName + "`. This stage "
                       "switches it on rhoCentralFoam's mass flux `phi` (rhoCentralFoam.C:195) only.");
        }
        types.push_back(type);
    }
    return types;
}

// R = I - 2.0*sqr(nHat), as basicSymmetryFvPatchField.C:106-115 and symmetryPlaneFvPatchField.C:118-131 build it
// for (iF + transform(R, iF))/2.0: sqr(n) = n*n, 2.0 times each component, I minus that.
tensor mirrorTensor(const vector& n)
{
    return tensor{1.0 - 2.0*(n.x*n.x), -(2.0*(n.x*n.y)), -(2.0*(n.x*n.z)),
                  -(2.0*(n.y*n.x)), 1.0 - 2.0*(n.y*n.y), -(2.0*(n.y*n.z)),
                  -(2.0*(n.z*n.x)), -(2.0*(n.z*n.y)), 1.0 - 2.0*(n.z*n.z)};
}

// The start directory, as OpenFOAM would read it. Time::setControls (Time.C:160-183) takes startFrom latestTime's or
// firstTime's directory from findTimes: every directory whose NAME reads as a number, whatever it holds. The shared
// resolveStartTime (start_time.cuh) skips one without U, which other brae solvers rely on; here a newer (or, for
// firstTime, older) directory it skipped is refused by name, since OpenFOAM would pick it and stop reading its fields.
// Then p, T and U must all be in the start directory: OpenFOAM's MUST_READ stops on any missing one.
void checkStartDirectory(const std::string& caseDir, const FoamDict& controlDict, const StartTime& st)
{
    namespace fs = std::filesystem;
    const std::string startFrom = controlDict.wordOr("startFrom", "latestTime");
    if (startFrom == "latestTime" || startFrom == "firstTime")
    {
        std::error_code ec;
        bool any = false;
        double best = 0;
        std::string bestName;
        for (const auto& e : fs::directory_iterator(caseDir, ec))
        {
            if (!e.is_directory()) continue;
            const std::string nm = e.path().filename().string();
            char* end = nullptr;
            const double t = std::strtod(nm.c_str(), &end);
            if (end == nm.c_str() || *end != '\0') continue;   // constant, system, 0.orig: not a time
            if (!any || (startFrom == "latestTime" ? t > best : t < best))
            {
                best = t;
                bestName = nm;
            }
            any = true;
        }
        if (any && best != st.value)
        {
            std::string missing;
            for (const char* f : {"U", "p", "T"})
                if (!fs::exists(caseDir + "/" + bestName + "/" + f) && !fs::exists(caseDir + "/" + bestName + "/" + f + ".gz"))
                    missing += std::string(missing.empty() ? "" : ", ") + f;
            refuse("startFrom " + startFrom + " selects time directory " + bestName + " (Time::setControls takes it by "
                   "its name, Time.C:160-183), and it has no " + (missing.empty() ? std::string("readable fields")
                   : missing) + ". OpenFOAM stops reading it; brae refuses rather than start from " + st.name
                   + " instead.");
        }
    }
    std::string missing;
    for (const char* f : {"U", "p", "T"})
        if (!fs::exists(caseDir + "/" + st.name + "/" + f) && !fs::exists(caseDir + "/" + st.name + "/" + f + ".gz"))
            missing += std::string(missing.empty() ? "" : ", ") + f;
    if (!missing.empty())
        refuse("the start time directory " + st.name + " has no " + missing + "; rhoCentralFoam reads U, p and T "
               "(MUST_READ: createFields.H and the thermo), and OpenFOAM stops on a missing one.");
}

} // namespace


// ---- the viscous correctors' controls (milestone G) -----------------------------------------------------------------
// fvSolution: U's and e's solves (rhoCentralFoam.C:236-243, 274-277), smoothSolver with GaussSeidel or symGaussSeidel,
// the controls read with OpenFOAM's defaults. fvSchemes: what the viscous terms resolve to -- grad(U) (tauMC), div(tauMC),
// laplacian(muEff,U), laplacian(alphahe,e), snGrad(U) (sigmaDotU), interpolate(muEff) -- refused unless it is the
// statement ported. Anything else is refused by name before a field is read.
static void readViscousControls(const std::string& caseDir, Case& cs)
{
    const FoamDict& fvSolution = *cs.fvSolution;
    const FoamDict* solvers = fvSolution.subDict("solvers");
    auto solveControls = [&](const char* fld, SmoothSolveControls& c) {
        const FoamDict* sd = solvers ? solvers->subDict(fld) : nullptr;
        if (!sd)
            refuse(std::string("fvSolution solvers has no entry for ") + fld + ". With mu > 0 rhoCentralFoam solves "
                   + fld + " implicitly (rhoCentralFoam.C:" + (fld[0] == 'U' ? "236-243" : "274-277") + "); OpenFOAM "
                   "v2412 stops at its first " + fld + " solve (`Entry '" + fld + "' not found in dictionary "
                   "system/fvSolution/solvers`). The tutorials' entry is `h`, for an energy they do not solve.");
        const std::string solver = sd->wordOr("solver", "");
        if (solver != "smoothSolver")
            refuse(std::string("fvSolution solvers has `") + solver + "` for " + fld + "; this stage ports "
                   "smoothSolver (with GaussSeidel or symGaussSeidel), in OpenFOAM's sequential sweep order.");
        c.smoother = sd->wordOr("smoother", "");
        if (c.smoother != "GaussSeidel" && c.smoother != "symGaussSeidel")
            refuse(std::string("fvSolution smoother `") + c.smoother + "` for " + fld + "; this stage ports "
                   "GaussSeidel and symGaussSeidel.");
        c.symmetric = (c.smoother == "symGaussSeidel");
        refuseSolverNormNone(sd, fld, "rhoCentralFoam's viscous corrector");
        c.tolerance = sd->scalarOr("tolerance", 1e-6);   // lduMatrixSolver.C readControls
        c.relTol = sd->scalarOr("relTol", 0);
        c.maxIter = static_cast<int>(sd->scalarOr("maxIter", 1000));
        c.minIter = static_cast<int>(sd->scalarOr("minIter", 0));
        c.nSweeps = static_cast<int>(sd->scalarOr("nSweeps", 1));   // smoothSolver.C readControls
        if (c.nSweeps < 1)
            refuse(std::string("fvSolution nSweeps ") + std::to_string(c.nSweeps) + " for " + fld + "; the fixed "
                   "sweep count without a residual (nSweeps < 0) is not ported.");
    };
    solveControls("U", cs.solveU);
    solveControls("e", cs.solveE);

    const FieldGradScheme gs = parseFieldGradScheme(caseDir, "U");
    if (!gs.gaussLinear || gs.leastSquares || gs.cellLimitK != 0 || !gs.unsupportedLimiter.empty())
        refuse("gradSchemes resolves grad(U) to `" + gs.raw + "`. tauMC = muEff*dev2(T(fvc::grad(U))) "
               "(rhoCentralFoam.C:220-221); this stage computes Gauss linear only.");
    if (schemeStatement(caseDir, "gradSchemes", "grad(U)") != "Gauss linear")
        refuse("gradSchemes resolves grad(U) to `" + schemeStatement(caseDir, "gradSchemes", "grad(U)") + "` (the literal "
               "entry, else the last matching pattern, else the default). tauMC = muEff*dev2(T(fvc::grad(U))) "
               "(rhoCentralFoam.C:220-221); this stage computes Gauss linear only.");
    // the energy laplacian's NAME is its diffusivity's: turbulence->alphaEff() is thermo.alphahe() under laminar
    // (heThermo.C:812, renamed `alphahe`) and thermo.alphaEff(alphat) under RAS (EddyDiffusivity.H:136-139,
    // heThermo.C:875, renamed `alphaEff`). Under RAS this checked the laminar name, so an entry for
    // laplacian(alphaEff,e) was never seen.
    const char* energyKey = cs.ras ? "laplacian(alphaEff,e)" : "laplacian(alphahe,e)";
    const char* energyWhat = cs.ras ? "fvm::laplacian(alphaEff, e), :278 (the field is thermo.alphaEff(alphat), heThermo.C:875)"
                                    : "fvm::laplacian(alphaEff, e), :278 (the field is thermo.alphahe(), heThermo.C:812)";
    const struct { const char* block; const char* key; const char* want; const char* what; } need[] = {
        {"divSchemes", "div(tauMC)", "Gauss linear", "fvc::div(tauMC), rhoCentralFoam.C:241"},
        {"laplacianSchemes", "laplacian(muEff,U)", "Gauss linear corrected", "fvm::laplacian(muEff, U), :240"},
        {"laplacianSchemes", energyKey, "Gauss linear corrected", energyWhat},
        {"snGradSchemes", "snGrad(U)", "corrected", "fvc::snGrad(U) in sigmaDotU, :251"},
        {"interpolationSchemes", "interpolate(muEff)", "linear", "fvc::interpolate(muEff) in sigmaDotU, :251"},
        // fvc::dotInterpolate(mesh.Sf(), tauMC) in sigmaDotU (:251), the scheme named dotInterpolate(S,tauMC)
        // (surfaceInterpolate.C:338); the device forms it linear (rhoCentralViscous.cu) and it was never checked
        {"interpolationSchemes", "dotInterpolate(S,tauMC)", "linear", "fvc::dotInterpolate(mesh.Sf(), tauMC) in sigmaDotU, :251"},
    };
    for (const auto& n : need)
    {
        const std::string st = schemeStatement(caseDir, n.block, n.key);
        if (st != n.want)
            refuse(std::string(n.block) + " resolves " + n.key + " to `" + st + "` (" + n.what + "); this stage "
                   "ports `" + n.want + "` for the viscous terms.");
    }
}

// Every coupled side of the mesh in the shared pair's form (Case::pairs). A cyclic's: buildCyclicInterfaces
// (cyclicFvPatch.C:45-92's weights and delta). An AMI side's: buildAMIInterfaces, the AMI's weights from the owner's
// overlaps (faceAreaWeightAMI) and the coupled geometry of cyclicAMIFvPatch.C (makeWeights on the AMI-interpolated
// neighbour deltas, delta = patchD - interpolate(nbrPatchD)), the stencil the legacy drivers' DeviceAMI reads; here it
// is copied into a CyclicInterface's amiOffsets/amiNbrCells/amiWeights, which DeviceCyclic's stencil (cyclicNbrValue)
// sums as AMIInterpolation::weightedSum does. A cyclicACMI side's is an AMI side's on the split geometry
// (buildGeometryPatchesAndAMI, `amis`): its coupled faces' areas scaled by the overlap mask (cyclicACMIPolyPatch.C:187-298,
// :347-348) and its weights and deltas cyclicACMIFvPatch's (cyclicACMIFvPatch.C:94-136, :239-280), the AMI's; its
// patchNeighbourField is the AMI's interpolate (cyclicACMIFvPatchField.C:291-327) and its value coupledFvPatchField's
// lerp (:549-550), so it is carried as a cyclicAMI side is, on its scaled faces
static std::vector<CyclicInterface> coupledPairs(
    const Case& cs,
    const std::vector<AMIInterface>& amis)
{
    std::vector<CyclicInterface> out = buildCyclicInterfaces(cs.m, cs.g, cs.patches);
    for (const AMIInterface& a : amis)
    {
        const std::string& name = cs.patches[static_cast<std::size_t>(a.patch)].name;
        if (!a.translational)
            refuse("mesh patch '" + name + "': its AMI pair is not translational (a rotation across it, "
                   "cyclicAMIFvPatchField.C:316-319), which rhoCentralFoam does not carry.");
        const std::size_t n = a.ownCell.size();
        if (static_cast<label>(n) != cs.patches[static_cast<std::size_t>(a.patch)].size || a.srcOffset.size() != n + 1
            || a.weights.size() != n || a.deltaCoeffs.size() != n || a.delta.size() != n || a.corrVec.size() != n
            || a.dOwn.size() != n)
            refuse("mesh patch '" + name + "': its AMI interface does not hold one entry a face.");
        CyclicInterface ci;
        ci.patch = a.patch;
        ci.nbrPatch = a.nbrPatch;
        ci.ami = true;
        ci.translational = true;
        ci.faceCells = a.ownCell;
        ci.nbrFaceCells.assign(n, label(-1));
        ci.amiOffsets = a.srcOffset;
        ci.amiNbrCells = a.nbrCell;
        ci.amiWeights = a.weight;
        ci.weights = a.weights;
        ci.deltaCoeffs = a.deltaCoeffs;
        ci.delta = a.delta;
        ci.corrVec = a.corrVec;
        ci.dOwn = a.dOwn;
        ci.dNbr.resize(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            ci.dNbr[i] = vector{a.dOwn[i].x - a.delta[i].x, a.dOwn[i].y - a.delta[i].y, a.dOwn[i].z - a.delta[i].z};
        }
        ci.separation = a.separation;
        out.push_back(std::move(ci));
    }
    return out;
}

Case readRhoCentralCase(const std::string& caseDir)
{
    Case cs;
    cs.caseDir = caseDir;

    // ---- controlDict: the clock (Time::setControls, readTimeControls.H) -----------------------------------------
    const FoamDict controlDict = readDict(caseDir + "/system/controlDict");
    const std::string app = controlDict.wordOr("application", "rhoCentralFoam");
    if (app != "rhoCentralFoam")
        refuse("controlDict names application `" + app + "`; this executable runs rhoCentralFoam cases.");
    if (!(controlDict.scalarOr("deltaT", 0) > 0)) refuse("controlDict deltaT must be positive.");
    // purgeWrite: all but the last N written time directories removed after each write (Time::writeObject,
    // purge_write.cuh); the driver holds the FIFO
    cs.purgeWrite = controlDict.intOr("purgeWrite", 0);
    cs.timeControls = TimeControls::read(controlDict);   // createTimeControls.H: adjustTimeStep, maxCo, maxDeltaT
    cs.writePrecision = controlDict.intOr("writePrecision", 6);
    const StartTime st = resolveStartTime(caseDir, controlDict);
    checkStartDirectory(caseDir, controlDict, st);
    cs.startName = st.name;
    cs.startTime = static_cast<scalar>(st.value);
    try
    {
        cs.clock.emplace(controlDict, caseDir + "/" + cs.startName, cs.startTime);
    }
    catch (const std::exception& e)
    {
        refuse(e.what());
    }
    if (!cs.clock->run())
        refuse("endTime is not beyond the start time " + cs.startName + ": nothing to run.");

    // ---- mesh motion (milestone K) ---------------------------------------------------------------------------------
    // createDynamicFvMesh.H: dynamicFvMesh::New -- staticFvMesh or no dictionary is a static mesh; dynamicMotionSolverFvMesh
    // with velocityComponentLaplacian (movingCone) runs through brae's shared DynamicMotionSolverFvMesh; the rest of the
    // shared class's motions (solidBody, displacementLaplacian, rigidBodyMotion) and every other dynamicFvMesh refused
    try
    {
        std::unique_ptr<DynamicMotionSolverFvMesh> mo =
            DynamicMotionSolverFvMesh::New(caseDir, caseDir + "/" + cs.startName, /*velocitySolvers=*/true);
        if (mo && mo->motionType() != "velocityComponentLaplacian" && mo->motionType() != "velocityLaplacian")
            refuse("constant/dynamicMeshDict asks for the `" + mo->motionType() + "` motion. rhoCentralFoam's port moves "
                   "its mesh with velocityComponentLaplacian (movingCone) and velocityLaplacian only; the shared class's "
                   "other motions are not gated with this solver.");
        cs.motion = std::move(mo);
    }
    catch (const std::exception& e)
    {
        refuse(e.what());
    }

    // ---- fvSchemes ------------------------------------------------------------------------------------------------
    const FoamDict fvSchemes = readDict(caseDir + "/system/fvSchemes");
    const std::string flux = fvSchemes.wordOr("fluxScheme", "Kurganov");   // readFluxScheme.H
    if (flux != "Kurganov" && flux != "Tadmor")
        refuse("fvSchemes fluxScheme `" + flux + "` is not a valid choice; options are Tadmor, Kurganov "
               "(readFluxScheme.H, where OpenFOAM stops with the same FatalError).");
    cs.tadmor = (flux == "Tadmor");

    // ddt: Euler, or localEuler (milestone I). LTS is fv::localEulerDdt::enabled(mesh) -- ddtSchemes `default`
    // localEuler (localEulerDdt.C:39-44) -- and every ddt the solver builds must then be localEuler too: a term on
    // another scheme beside an LTS loop is a mix this port refuses rather than guesses at.
    {
        const std::string def = schemeStatement(caseDir, "ddtSchemes", "default");
        for (const char* term : {"ddt(rho)", "ddt(rhoU)", "ddt(rhoE)", "ddt(rho,U)", "ddt(rho,e)"})
        {
            const std::string ddt = schemeStatement(caseDir, "ddtSchemes", term);
            if (ddt != "Euler" && ddt != "localEuler")
                refuse("ddtSchemes resolves " + std::string(term) + " to `" + ddt + "`. Euler and localEuler (LTS, "
                       "milestone I) are ported; the other ddt schemes are not.");
            if ((def == "localEuler") != (ddt == "localEuler"))
                refuse("ddtSchemes resolves " + std::string(term) + " to `" + ddt + "` with `default " + def + "`: "
                       "LTS is decided by the default (localEulerDdt.C), and a mix of localEuler and Euler terms is "
                       "not ported.");
        }
        cs.lts = (def == "localEuler");
        if (cs.lts)
        {
            const FoamDict cd = readDict(caseDir + "/system/controlDict");
            cs.rDeltaTSmoothingCoeff = cd.scalarOr("rDeltaTSmoothingCoeff", 0.02);   // setRDeltaT.H:4-11
        }
    }

    const std::string rRho = schemeStatement(caseDir, "interpolationSchemes", "reconstruct(rho)");
    const std::string rU   = schemeStatement(caseDir, "interpolationSchemes", "reconstruct(U)");
    const std::string rT   = schemeStatement(caseDir, "interpolationSchemes", "reconstruct(T)");
    cs.limRho = reconstructLimiter(rRho, "reconstruct(rho)", false);
    cs.limT = reconstructLimiter(rT, "reconstruct(T)", false);   // it reconstructs rPsi, e and c
    cs.limU = reconstructLimiter(rU, "reconstruct(U)", true);    // it reconstructs rhoU
    cs.reconRho = rRho;
    cs.reconT = rT;
    cs.reconU = rU;
    // the limiters' gradients: LimitedScheme.C:54 builds them with fvc::grad of the reconstructed field itself -- ONLY a
    // limited scheme does: upwind and linear (upwind.H, linear.H) take no gradient, and a case that names them while its
    // gradSchemes default is something brae does not compute was refused for a gradient OpenFOAM never forms
    const auto limited = [](scalar lim) { return lim != kUpwindTwoByk && lim != kLinearReconTwoByk; };
    std::vector<const char*> limitedFields;
    if (limited(cs.limRho)) limitedFields.push_back("rho");
    if (limited(cs.limU)) limitedFields.push_back("rhoU");
    if (limited(cs.limT)) limitedFields.insert(limitedFields.end(), {"rPsi", "e", "c"});
    for (const char* fld : limitedFields)
    {
        const FieldGradScheme gs = parseFieldGradScheme(caseDir, fld);
        if (!gs.gaussLinear || gs.leastSquares || gs.cellLimitK != 0 || !gs.unsupportedLimiter.empty())
        {
            // the statement without its `default` keyword, white space collapsed
            std::string raw;
            for (char ch : gs.raw)
            {
                const bool ws = (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n');
                if (ws) { if (!raw.empty() && raw.back() != ' ') raw += ' '; }
                else raw += ch;
            }
            const bool viaDefault = (raw.rfind("default ", 0) == 0);
            if (viaDefault) raw = raw.substr(8);
            refuse(std::string("gradSchemes resolves grad(") + fld + ") to `" + raw + "`"
                   + (viaDefault ? " (its default)" : "") + ". The vanLeer limiter reads that gradient "
                   "(LimitedScheme.C:54); this stage computes Gauss linear only.");
        }
        // ...and as OpenFOAM resolves the name, a quoted pattern included, which the text search above does not see
        const std::string ofGrad = schemeStatement(caseDir, "gradSchemes", std::string("grad(") + fld + ")");
        if (ofGrad != "Gauss linear")
            refuse(std::string("gradSchemes resolves grad(") + fld + ") to `" + ofGrad + "` (the literal entry, else the "
                   "last matching pattern, else the default). The limiter reads that gradient (LimitedScheme.C:54); this "
                   "stage computes Gauss linear only.");
    }

    // ---- fvSolution: the three diagonal solves --------------------------------------------------------------------
    // fvm::ddt(rho) + fvc::div(phi) and its two siblings (rhoCentralFoam.C:224-231) are DIAGONAL matrices, and
    // lduMatrix::solver::New returns diagonalSolver for any diagonal matrix whatever the entry names
    // (lduMatrixSolver.C:53-67): the entry must exist (solution::solverDict, a subDict) and carry a `solver` word
    // (get<word>, lduMatrixSolver.C:150), nothing else. Any other name was refused here; it runs now, as the diagonal
    // solve brae always ran (x = source/diag).
    cs.fvSolution = std::make_shared<FoamDict>(readDict(caseDir + "/system/fvSolution"));
    {
        const FoamDict* solvers = cs.fvSolution->subDict("solvers");
        for (const char* fld : {"rho", "rhoU", "rhoE"})
        {
            const FoamDict* sd = solvers ? solvers->subDict(fld) : nullptr;
            if (!sd)
                refuse(std::string("fvSolution solvers has no entry for ") + fld + "; OpenFOAM looks one up for its "
                       "solve (solution::solverDict) and stops without it.");
            if (sd->wordOr("solver", "").empty())
                refuse(std::string("fvSolution solvers' entry for ") + fld + " names no `solver`; OpenFOAM reads the "
                       "word (lduMatrixSolver.C:150) and stops without it, before it finds the matrix diagonal.");
            // diagonalSolver's base reads `norm` too (lduMatrixSolver.C:187,203): a name outside the three stops
            readSolverNorm(sd, fld).noNorm();
        }
    }

    // ---- thermophysicalProperties ---------------------------------------------------------------------------------
    {
        cs.thermophysicalProperties = std::make_shared<FoamDict>(readDict(caseDir + "/constant/thermophysicalProperties"));
        const FoamDict& tp = *cs.thermophysicalProperties;
        const FoamDict* tt = tp.subDict("thermoType");
        if (!tt) refuse("constant/thermophysicalProperties has no thermoType.");
        const struct { const char* key; const char* want; const char* why; } need[] = {
            {"type", "hePsiThermo", "rhoCentralFoam builds a psiThermo (createFields.H); hePsiThermo is the one ported"},
            {"mixture", "pureMixture", "multi-species mixtures are not ported"},
            {"transport", "const|sutherland", "const and sutherland transport are ported (milestones G and H)"},
            {"thermo", "hConst|janaf", "hConst and janaf are ported (janaf: milestone I); eConst is not"},
            {"equationOfState", "perfectGas", "the psi = 1/(R T) equation of state is the one ported"},
            {"specie", "specie", "the specie model"},
            {"energy", "sensibleInternalEnergy", "rhoCentralFoam transports e (createFields.H: e = thermo.he())"},
        };
        for (const auto& n : need)
        {
            const std::string v = tt->wordOr(n.key, "");
            if (std::string(n.key) == "transport" && (v == "const" || v == "sutherland")) continue;
            if (std::string(n.key) == "thermo" && (v == "hConst" || v == "janaf")) continue;
            if (v != n.want)
                refuse(std::string("thermoType ") + n.key + " is `" + v + "`; this stage ports `" + n.want + "` ("
                       + n.why + ").");
        }
        const FoamDict* mix = tp.subDict("mixture");
        const FoamDict* sp  = mix ? mix->subDict("specie") : nullptr;
        const FoamDict* th  = mix ? mix->subDict("thermodynamics") : nullptr;
        const FoamDict* tr  = mix ? mix->subDict("transport") : nullptr;
        if (!sp || !th || !tr) refuse("thermophysicalProperties mixture needs specie, thermodynamics and transport.");
        const scalar W = sp->scalarOr("molWeight", 0);
        if (!(W > 0)) refuse("mixture.specie.molWeight must be positive.");
        cs.gas.R     = foamRR()/W;   // specie::R() = RR/molWeight_ (specieI.H:87-90)
        cs.gas.Tstd  = foamTstd();
        if (tt->wordOr("thermo", "") == "janaf" && tt->wordOr("transport", "") != "sutherland")
            refuse("thermoType " + tt->wordOr("transport", "") + " transport with janaf: OpenFOAM v2412 has no such psiThermo "
                   "(\"Unknown psiThermo type\"; with sensibleInternalEnergy on a perfectGas it builds const<hConst>, "
                   "sutherland<hConst> and sutherland<janaf>).");
        if (tt->wordOr("thermo", "") == "janaf")
        {
            // janafThermo.C:63-79: Tlow, Thigh, Tcommon, highCpCoeffs and lowCpCoeffs (7 each), each coefficient
            // multiplied by R; checkInputData (:33-55): Tlow < Thigh, Tlow < Tcommon <= Thigh
            for (const char* k : {"Tlow", "Thigh", "Tcommon", "highCpCoeffs", "lowCpCoeffs"})
                if (!th->found(k)) refuse(std::string("thermophysicalProperties mixture.thermodynamics (janaf) has no `") + k + "`.");
            cs.gas.janaf   = 1;
            cs.gas.Tlow    = th->scalarOr("Tlow", 0);
            cs.gas.Thigh   = th->scalarOr("Thigh", 0);
            cs.gas.Tcommon = th->scalarOr("Tcommon", 0);
            const std::vector<scalar> hi = th->scalarListOr("highCpCoeffs", {});
            const std::vector<scalar> lo = th->scalarListOr("lowCpCoeffs", {});
            if (hi.size() != 7 || lo.size() != 7)
                refuse("janaf highCpCoeffs and lowCpCoeffs need 7 coefficients each (janafThermo.H nCoeffs_).");
            for (int i = 0; i < 7; ++i)
            {
                cs.gas.highCp[i] = hi[static_cast<std::size_t>(i)]*cs.gas.R;
                cs.gas.lowCp[i]  = lo[static_cast<std::size_t>(i)]*cs.gas.R;
            }
            if (cs.gas.Tlow >= cs.gas.Thigh) refuse("janaf Tlow >= Thigh (janafThermo.C:35-40).");
            if (cs.gas.Tcommon <= cs.gas.Tlow) refuse("janaf Tcommon <= Tlow (janafThermo.C:42-47).");
            if (cs.gas.Tcommon > cs.gas.Thigh) refuse("janaf Tcommon > Thigh (janafThermo.C:49-54).");
        }
        else
        {
        cs.gas.Cp    = th->scalarOr("Cp", 0);
        cs.gas.Tref  = th->scalarOr("Tref", foamTstd());   // hConstThermo.C:41
        cs.gas.Hsref = th->scalarOr("Href", 0);            // hConstThermo.C:41 reads Hsref_ from `Href`
        // Hf: hConstThermo's constructor reads it (hConstThermo.C:39), and only the absolute energy and enthalpy (Ha, Ea)
        // add it; rhoCentralFoam's sensibleInternalEnergy never does. Taken as read, as OpenFOAM takes it.
        th->find("Hf");
        if (!(cs.gas.Cp > cs.gas.R)) refuse("mixture Cp must exceed R (Cv = Cp - R must be positive).");
        }
        if (tt->wordOr("transport", "") == "sutherland")
        {
            // sutherlandTransport.C: As and Ts (Pr is not read); mu(T) > 0 everywhere, so createFieldRefs.H's
            // inviscid is false: the viscous correctors run (milestone H)
            if (!tr->found("As") || !tr->found("Ts"))
                refuse("thermophysicalProperties mixture.transport (sutherland) needs As and Ts (sutherlandTransport.C).");
            cs.gas.sutherland = 1;
            cs.gas.As = tr->scalarOr("As", 0);
            cs.gas.Ts = tr->scalarOr("Ts", 0);
            if (!(cs.gas.As > 0) || cs.gas.Ts < 0)
                refuse("sutherland As must be positive and Ts not negative.");
            cs.viscous = true;
        }
        else
        {
        if (!tr->found("mu") || !tr->found("Pr"))
            refuse("thermophysicalProperties mixture.transport needs mu and Pr (constTransport.C:37-38 reads both).");
        const scalar mu = tr->scalarOr("mu", -1);
        const scalar Pr = tr->scalarOr("Pr", 0);
        if (mu < 0) refuse("transport mu is " + std::to_string(mu) + ": a negative viscosity.");
        cs.gas.mu = mu;
        cs.gas.rPr = 1.0/Pr;   // constTransport.C:38, rPr_(1.0/Pr), read whatever mu is
        // createFieldRefs.H: inviscid unless max(thermo.mu()) > 0. Viscous: the implicit U and e correctors and
        // sigmaDotU (rhoCentralFoam.C:234-244, 246-256, 273-282), milestone G
        cs.viscous = mu > 0;
        if (cs.viscous && !(Pr > 0)) refuse("transport Pr is " + std::to_string(Pr) + "; alphah = mu/Pr needs Pr > 0.");
        }
    }
    // ---- turbulence: laminar, or RAS (milestone J; the model and its fields: compressibleRAS::readCase) -----------
    {
        std::string tpath = caseDir + "/constant/turbulenceProperties";
        if (!std::filesystem::exists(tpath)) tpath = caseDir + "/constant/momentumTransport";
        if (!std::filesystem::exists(tpath)) refuse("no constant/turbulenceProperties (or momentumTransport).");
        cs.turbulenceProperties = std::make_shared<FoamDict>(readDict(tpath));
        const FoamDict& t = *cs.turbulenceProperties;
        const std::string sim = t.wordOr("simulationType", "");
        if (sim != "laminar" && sim != "RAS")
            refuse("simulationType is `" + sim + "`; laminar and RAS (kOmegaSST, milestone J) are ported; LES is not.");
        cs.ras = (sim == "RAS");
        // createFieldRefs.H decides inviscid on the LAMINAR mu alone: with every mu 0 rhoCentralFoam runs no viscous
        // corrector and never reads muEff or alphaEff, whatever the turbulence model computes
        if (cs.ras && !cs.viscous)
            refuse("simulationType RAS with a laminar mu of 0: rhoCentralFoam then runs inviscid (createFieldRefs.H) and "
                   "the model's muEff and alphaEff reach no equation; not ported as a turbulent case.");
        if (const FoamDict* lam = t.subDict("laminar"))
        {
            const std::string model = lam->wordOr("model", lam->wordOr("laminarModel", "Stokes"));
            if (model != "Stokes")
                refuse("laminar model `" + model + "` is not ported; Stokes (the default) is.");
        }
    }
    // the viscous correctors' controls, once the turbulence is known: the energy laplacian's name is the model's
    if (cs.viscous) readViscousControls(caseDir, cs);

    // ---- mesh -----------------------------------------------------------------------------------------------------
    // polyMesh reads each file from its own instance, searched back from the start time (polyMesh.C): a moving
    // mesh's restart takes its points from the start directory, its faces from constant
    {
        const cpu::timePaths::MeshInstances mi =
            cpu::timePaths::meshInstancesForStartDir(caseDir, caseDir + "/" + cs.startName);
        cs.m.read(mi.pointsDir(caseDir), mi.facesDir(caseDir), mi.boundaryDir(caseDir));
        // A mappedWall is a wall that carries a mappedPatchBase: mappedWallPolyPatch derives from wallPolyPatch and
        // mappedPatchBase (mappedWallPolyPatch.H:60-63), mappedWallFvPatch from wallFvPatch
        // (mappedWallFvPatch.H:52-54), so OpenFOAM's wall distance and the wall functions of the RAS closure take it as
        // a wall, where brae keys them on type `wall` (compressibleRAS_cpp.cu). Run as one; the boundary file's type
        // stays in meshType for the coupled thermal conditions that sample through it (resolveThermalPairs). The mapped
        // family's conditions on it are refused by the sampler, which takes a mappedPatch (mapped_patch_sampling.cuh).
        // On a laminar case the type moves nothing else here: the viscous correctors and the energy boundary key on the
        // field's condition, not on the mesh patch's type.
        // CONTROL BRAE_CONTROL_MAPPED_WALL_AS_PATCH=1: a plain patch
        {
            static const bool asPatch = std::getenv("BRAE_CONTROL_MAPPED_WALL_AS_PATCH") != nullptr;
            for (std::size_t i = 0; i < cs.m.patches().size(); ++i)
            {
                if (cs.m.patches()[i].type == "mappedWall")
                {
                    cs.m.runPatchAs(i, asPatch ? "patch" : "wall");
                }
            }
        }
        if (!cs.motion && mi.points != "constant")
            refuse("the start time's points are in " + mi.points + "/polyMesh: a moved mesh, with no motion in "
                   "constant/dynamicMeshDict to continue it.");
    }
    // the geometry, the patches and every AMI side's interface in the one order a cyclicACMI needs: its coupled and
    // non-overlap faces split their area by the overlap mask before the cells' geometry is built from them
    // (cyclicACMIPolyPatch.C:444-459, scalePatchFaceAreas at :187-298); without one it is g.build, buildPatches and the
    // AMIs.
    // laminarACMI: buildPatches' shared ACMI refusal is about the k-epsilon transport across the pair, which a laminar case
    // runs none of (a RAS model with a coupled pair is refused below by name)
    std::vector<AMIInterface> amis;
    refuseACMITimeVaryingScale(cs.m, "rhoCentralFoam");
    // a fail-proof, BRAE_CONTROL_RCF_ACMI_UNSCALED=1: the geometry built with no split, each cyclicACMI face and its
    // non-overlap wall both at the whole face's area -- the pair's own patch fields and weights, the areas wrong
    static const bool acmiUnscaled = std::getenv("BRAE_CONTROL_RCF_ACMI_UNSCALED") != nullptr;
    if (acmiUnscaled)
    {
        cs.g.build(cs.m);
        cs.patches = buildPatches(cs.m, cs.g, false, !cs.ras);
        amis = buildAMIInterfaces(cs.m, cs.g, cs.patches);
    }
    else
    {
        buildGeometryPatchesAndAMI(cs.m, cs.g, cs.patches, amis, cs.startTime, !cs.ras);
    }
    for (const FvPatch& p : cs.patches)
    {
        // a translational cyclic (and cyclicSlip, nonuniformTransformCyclic: cyclicFvPatchField under their own names,
        // run as a cyclic, isCyclicAliasType) is carried by the CUDA arm's coupled faces (rhoCentralFlux.cu,
        // coupledFaceKernel); a rotational one's transform of the neighbour's values and gradients is not
        if (p.type == "cyclic")
        {
            const PatchInfo& info = cs.m.patches()[static_cast<std::size_t>(&p - cs.patches.data())];
            if (info.transform == "rotational")
                refuse("mesh patch '" + p.name + "' is a rotational " + info.meshType + ": the neighbour's "
                       "values and gradients transformed across the pair (cyclicFvPatchField.C:131-157, "
                       "transformFvPatchField) are not ported in rhoCentralFoam; a translational pair is.");
            // ...nor one whose transform OpenFOAM finds from the geometry (`transform unknown`, a
            // nonuniformTransformCyclic): the pair's faces have to face each other, nf = -nf_nbr, or
            // cyclicFvPatch::doTransform() turns the neighbour's values (coupledPolyPatch::calcTransformTensors)
            const auto nbr = std::find_if(cs.patches.begin(), cs.patches.end(),
                                          [&](const FvPatch& q) { return q.name == info.neighbourPatch; });
            if (nbr == cs.patches.end() || nbr->size != p.size)
                refuse("mesh patch '" + p.name + "': its neighbourPatch '" + info.neighbourPatch
                       + "' is not a patch of the same size.");
            for (label i = 0; i < p.size; ++i)
            {
                const vector& a = cs.g.Sf()[p.start + i];
                const vector& b = cs.g.Sf()[nbr->start + i];
                const scalar ma = cs.g.magSf()[p.start + i];
                const scalar mb = cs.g.magSf()[nbr->start + i];
                const vector s{a.x/ma + b.x/mb, a.y/ma + b.y/mb, a.z/ma + b.z/mb};
                if (std::sqrt(s.x*s.x + s.y*s.y + s.z*s.z) > 1e-6)
                    refuse("mesh patch '" + p.name + "' (" + info.meshType + ") face " + std::to_string(i)
                           + " does not face its neighbour's: a transformed pair (cyclicFvPatchField.C:131-157) is "
                           "not ported in rhoCentralFoam; a translational pair is.");
            }
            continue;
        }
        // a translational cyclicAMI, or a cyclicPeriodicAMI whose period is translational: the same coupled faces, each
        // face's neighbour the AMI's weighted sum over the other side's cells (cyclicAMIFvPatchField.C:297-322). A
        // rotational pair's transform is not ported, as for the cyclic
        if (p.type == "cyclicAMI" || p.type == "cyclicPeriodicAMI")
        {
            const PatchInfo& info = cs.m.patches()[static_cast<std::size_t>(&p - cs.patches.data())];
            if (info.transform == "rotational")
                refuse("mesh patch '" + p.name + "' is a rotational " + p.type + ": the neighbour's values and "
                       "gradients transformed across the pair (cyclicAMIFvPatchField.C:316-319) are not ported in "
                       "rhoCentralFoam; a translational pair is.");
            if (p.type == "cyclicPeriodicAMI")
            {
                const auto per = std::find_if(cs.m.patches().begin(), cs.m.patches().end(),
                                              [&](const PatchInfo& q) { return q.name == info.periodicPatch; });
                if (per == cs.m.patches().end() || per->transform == "rotational")
                    refuse("mesh patch '" + p.name + "' is a cyclicPeriodicAMI whose periodicPatch '" + info.periodicPatch
                           + "' is not a translational patch of the mesh: a rotational period's tiling "
                           "(cyclicPeriodicAMIPolyPatch::resetAMI) is not ported in rhoCentralFoam.");
            }
            continue;
        }
        // a cyclicACMI: an AMI side on its split faces (coupledPairs), its non-overlap patch a patch of its own whose
        // faces hold the rest of each face's area. Its scale is constant here (refuseACMITimeVaryingScale above); a
        // rotational one's transform is not ported, as the cyclicAMI's
        if (p.type == "cyclicACMI")
        {
            const PatchInfo& info = cs.m.patches()[static_cast<std::size_t>(&p - cs.patches.data())];
            if (info.transform == "rotational")
                refuse("mesh patch '" + p.name + "' is a rotational cyclicACMI: the neighbour's values and gradients "
                       "transformed across the pair are not ported in rhoCentralFoam; a translational pair is.");
            continue;
        }
        if (p.type != "patch" && p.type != "wall" && p.type != "empty" && p.type != "mappedPatch"
            && !isTransformConstraint(p.type))
            refuse("mesh patch '" + p.name + "' is of type `" + p.type + "`. This stage runs patch, wall, empty, "
                   "mappedPatch, symmetryPlane, symmetry, wedge, and translational cyclic, cyclicAMI, "
                   "cyclicPeriodicAMI and cyclicACMI patches; processor patches are not ported.");
    }
    cs.sd  = solutionDirections(cs.patches);
    cs.nC  = cs.m.nCells();
    cs.nIF = cs.m.nInternalFaces();
    // the flat boundary skips the coupled patches, as DeviceMesh's does (device_mesh.cuh, isCoupledInterfaceType);
    // the patches must still follow each other in mesh face order
    cs.pCoupled.assign(cs.patches.size(), 0);
    label meshFace = cs.nIF;
    for (std::size_t pi = 0; pi < cs.patches.size(); ++pi)
    {
        const FvPatch& p = cs.patches[pi];
        if (p.start != meshFace)
            refuse("patch '" + p.name + "' does not start where the previous one ended.");
        meshFace += p.size;
        if (isCoupledInterfaceType(p.type))
        {
            cs.pCoupled[pi] = 1;
            cs.coupled = true;
            continue;
        }
        for (label i = 0; i < p.size; ++i)
        {
            cs.bCell.push_back(p.faceCells[i]);
            cs.bPatch.push_back(static_cast<int>(pi));
            cs.bEmpty.push_back(p.type == "empty" ? 1 : 0);
        }
        cs.nB += p.size;
    }

    // ---- patch-field types ---------------------------------------------------------------------------------------------
    const std::string dir = caseDir + "/" + cs.startName;
    const std::vector<std::string> Utypes = checkPatchFieldTypes(readField<vector>(dir + "/U"), cs.patches, "U");
    const std::vector<std::string> ptypes = checkPatchFieldTypes(readField<scalar>(dir + "/p"), cs.patches, "p");
    const std::vector<std::string> Ttypes = checkPatchFieldTypes(readField<scalar>(dir + "/T"), cs.patches, "T");
    cs.Ttype = Ttypes;
    const FieldData<scalar> pfd = readField<scalar>(dir + "/p");
    const FieldData<scalar> Tfd = readField<scalar>(dir + "/T");
    const FieldData<vector> Ufd = readField<vector>(dir + "/U");
    // `useImplicit true` (refuseUseImplicit has where OpenFOAM reads it). rhoCentralFoam's matrices are rho's, rhoU's
    // and rhoE's (rhoCentralFoam.C:224, :227, :259; fields made from rho, U and e, createFields.H:27-63, whose
    // patches carry no flag), and, viscous only, U's and e's (:235-245, :273-282), e taking T's flags (heThermo.C:86).
    // So U's flag stops OpenFOAM's viscous U solve (fvMatrixSolve.C:116-120), T's assembles e's
    // (turbulentTemperatureRadCoupledMixed's this port carries: ThermalPatch::useImplicit, ViscousCorrectors), and p,
    // never a solved field, is inert, as U and T are inviscid. k, omega, nut and alphat: compressibleRAS::readCase.
    // They were read past before (unit VFUI)
    {
        const char* const who = "rhoCentralFoam";
        const char* const inviscid = cs.viscous ? nullptr
                                                : "an inviscid rhoCentralFoam solves no matrix of U or e "
                                                  "(rhoCentralFoam.C:235, :273; createFieldRefs.H:5-8)";
        refuseUseImplicit(Ufd, "U", who, nullptr, inviscid);
        refuseUseImplicit(Tfd, "T", who, "compressible::turbulentTemperatureRadCoupledMixed", inviscid);
        refuseUseImplicit(pfd, "p", who, nullptr,
                          "rhoCentralFoam solves no matrix of p (it assigns p = rho/psi, rhoCentralFoam.C:284-287)");
    }
    // the coded conditions on U and p and the expression conditions on p (isAcceptedSharedType): each patch's faces and
    // what its updates run, read from the field file's text as DeviceSimpleSolver's drivers read them (coded_bc_specs.cuh,
    // expr_bc_specs.cuh). A patch whose type comes from an entry that is not its own name's (a pattern, a group) is
    // refused: the snippet and the expressions are read from the patch's own entry
    {
        const std::vector<CodedBCSpec> codedU = parseCodedBCs(dir + "/U");
        const std::vector<CodedBCSpec> codedP = parseCodedBCs(dir + "/p");
        const std::vector<ExprBCSpec> exprP = parseExprBCs(dir + "/p");
        label k0 = 0;
        for (std::size_t pi = 0; pi < cs.patches.size(); ++pi)
        {
            const FvPatch& p = cs.patches[pi];
            if (cs.coupledPatch(pi)) continue;   // no flat face: its field is the pair's constraint type
            for (const char* field : {"U", "p"})
            {
                const bool onU = std::string(field) == "U";
                const std::string& t = onU ? Utypes[pi] : ptypes[pi];
                if (t != "codedFixedValue" && t != "codedMixed" && t != "exprFixedValue" && t != "exprMixed")
                {
                    continue;
                }
                // mesh.update() evaluates U's patches at the motion's instant (dynamicMotionSolverFvMesh's
                // U.correctBoundaryConditions(), the arm's moveMesh), where this port runs no snippet
                if (cs.motion)
                {
                    refuse(std::string(field) + " patch '" + p.name + "' is `" + t + "` on a moving mesh: mesh.update() "
                           "evaluates U's patches at the motion's instant, where this port does not run the "
                           "condition's update.");
                }
                if (t == "exprFixedValue" || t == "exprMixed")
                {
                    const ExprBCSpec* hit = nullptr;
                    for (const ExprBCSpec& e : exprP)
                    {
                        if (e.patch == p.name)
                        {
                            hit = &e;
                        }
                    }
                    if (!hit)
                    {
                        refuse("p patch '" + p.name + "' is `" + t + "` from an entry that is not keyed by the patch's "
                               "own name (a pattern or a group); this port reads the expressions from the patch's own "
                               "entry only.");
                    }
                    Case::ExprPatch e;
                    e.spec = *hit;
                    e.plan = exprPatchPlan(*hit, "brae rhoCentralFoam");
                    e.first = k0;
                    e.count = p.size;
                    cs.exprPatches.push_back(std::move(e));
                    continue;
                }
                const std::vector<CodedBCSpec>& specs = onU ? codedU : codedP;
                const CodedBCSpec* hit = nullptr;
                for (const CodedBCSpec& c : specs)
                {
                    if (c.patch == p.name)
                    {
                        hit = &c;
                    }
                }
                if (!hit || hit->mixed != (t == "codedMixed"))
                {
                    refuse(std::string(field) + " patch '" + p.name + "' is `" + t + "` from an entry that is not keyed "
                           "by the patch's own name (a pattern or a group); this port reads the snippet from the patch's "
                           "own entry only.");
                }
                Case::CodedPatch c;
                c.spec = *hit;
                c.onU = onU;
                c.first = k0;
                c.count = p.size;
                cs.codedPatches.push_back(std::move(c));
            }
            k0 += p.size;
        }
        // the shared factory builds an expression patch only where its driver evaluates the expressions at every update
        // (fv_patch_field.cuh, patchExpressionsEvaluated): the CUDA arm does, on p
        if (!cs.exprPatches.empty())
        {
            patchExpressionsEvaluated() = true;
        }
    }
    // the rarefied-gas walls (milestone I; rhoCentralFoam/BCs, built into librhoCentralFoam): their own keywords, from
    // the field files' dictionaries
    const bool anySlipWall = std::find(Utypes.begin(), Utypes.end(), "maxwellSlipU") != Utypes.end()
                          || std::find(Ttypes.begin(), Ttypes.end(), "smoluchowskiJumpT") != Ttypes.end();
    std::optional<FoamDict> Udict, Tdict;
    if (anySlipWall)
    {
        Udict.emplace(readDict(dir + "/U"));
        Tdict.emplace(readDict(dir + "/T"));
        if (!cs.viscous)
            refuse("maxwellSlipU and smoluchowskiJumpT read mu, tauMC and the viscous solves (rhoCentralFoam/BCs); this "
                   "port runs them on a viscous case only (mu > 0), where milestone I validates them.");
        // smoluchowskiJumpT reads Pr from mixture.transport, "consistent with rhoCentralFoam"
        // (smoluchowskiJumpTFvPatchScalarField.C:171-176): required there even under sutherland, which ignores it
        if (std::find(Ttypes.begin(), Ttypes.end(), "smoluchowskiJumpT") != Ttypes.end())
        {
            // the case's own object (Case::thermophysicalProperties), so the unread-entry audit sees this question
            const FoamDict& tp = *cs.thermophysicalProperties;
            const FoamDict* mix = tp.subDict("mixture");
            const FoamDict* tr = mix ? mix->subDict("transport") : nullptr;
            if (!tr || !tr->found("Pr"))
                refuse("smoluchowskiJumpT reads Pr from thermophysicalProperties mixture.transport "
                       "(smoluchowskiJumpTFvPatchScalarField.C:171-176); it is missing.");
            cs.sjPr = tr->scalarOr("Pr", 0);
        }
    }
    // a patch's `uniform` entry (OpenFOAM's Field(name, dict, size)); nonuniform ones are not ported for these walls
    auto uniformScalar = [&](const FoamDict* d, const std::string& key, const std::string& what) -> scalar {
        const std::vector<std::string>* t = d ? d->find(key) : nullptr;
        if (!t || t->size() < 2 || (*t)[0] != "uniform")
            refuse(what + ": `" + key + "` must be `uniform <value>` here (nonuniform walls are not ported).");
        return std::stod((*t)[1]);
    };
    auto uniformVector = [&](const FoamDict* d, const std::string& key, const std::string& what) -> vector {
        const std::vector<std::string>* t = d ? d->find(key) : nullptr;
        std::vector<scalar> v;
        if (t && !t->empty() && (*t)[0] == "uniform")
            for (std::size_t i = 1; i < t->size(); ++i)
            {
                std::string w = (*t)[i];
                w.erase(std::remove(w.begin(), w.end(), '('), w.end());
                w.erase(std::remove(w.begin(), w.end(), ')'), w.end());
                if (!w.empty()) v.push_back(std::stod(w));
            }
        if (v.size() != 3) refuse(what + ": `" + key + "` must be `uniform (x y z)` here (nonuniform walls are not ported).");
        return vector{v[0], v[1], v[2]};
    };
    auto patchDict = [&](const std::optional<FoamDict>& f, const std::string& name) -> const FoamDict* {
        const FoamDict* bf = f ? f->subDict("boundaryField") : nullptr;
        return bf ? bf->subDict(name) : nullptr;
    };

    // ---- the transform patches, face by face (rhoCentralPatchUpdate.cuh) -----------------------------------------------
    cs.bRhoConstraint.assign(cs.nB, 0);
    cs.bTseedOwn.assign(cs.nB, 0);
    cs.bUTransform.assign(cs.nB, transformNone);
    cs.bUR.assign(cs.nB, tensor{1, 0, 0, 0, 1, 0, 0, 0, 1});
    cs.bInletOutlet.assign(cs.nB, 0);
    cs.bIoStartsOn.assign(cs.nB, 0);
    label k0 = 0;
    for (std::size_t pi = 0; pi < cs.patches.size(); ++pi)
    {
        const FvPatch& p = cs.patches[pi];
        if (cs.coupledPatch(pi)) continue;   // no flat face: the CUDA arm's coupled faces carry it
        const std::string& Ut = Utypes[pi];
        // symmetryPlanePolyPatch::calcGeometry (symmetryPlanePolyPatch.C:48-89): ONE normal, the area-weighted
        // gSum(faceAreas).normalise(ROOTVSMALL), and a patch whose face normal leaves it by magSqr > SMALL refused
        vector nPlane{0, 0, 0};
        if (p.type == "symmetryPlane" && p.size)
        {
            const std::vector<vector>& Sf = cs.g.Sf();
            vector s{0, 0, 0};
            for (label i = 0; i < p.size; ++i) s = s + Sf[p.start + i];
            const scalar ms = mag(s);
            nPlane = (ms < kROOTVSMALL) ? vector{0, 0, 0} : vector{s.x/ms, s.y/ms, s.z/ms};
            for (label i = 0; i < p.size; ++i)
            {
                const vector& a = Sf[p.start + i];
                const scalar ma = mag(a);
                if (ma > kROOTVSMALL && magSqr(nPlane - vector{a.x/ma, a.y/ma, a.z/ma}) > kSMALL)
                    refuse("symmetryPlane patch '" + p.name + "' is not planar (symmetryPlanePolyPatch.C:68-87); "
                           "OpenFOAM refuses it too and asks for a `symmetry` patch.");
            }
        }
        tensor faceT{1, 0, 0, 0, 1, 0, 0, 0, 1};
        if (p.type == "wedge" && p.size)
        {
            try
            {
                faceT = wedgeGeometry(p).faceT;   // wedgePolyPatch::calcGeometry, wedge_patch.cuh
            }
            catch (const std::exception& e)
            {
                refuse(e.what());
            }
        }
        // the nozzle boundaries' faces and their per-face references (milestone H)
        {
            auto ref = [](const PatchFieldData<scalar>* d, label i) {
                return d->inletUniform ? d->inletUniformValue : d->inletValues[static_cast<std::size_t>(i)];
            };
            if (ptypes[pi] == "totalPressure" || ptypes[pi] == "uniformTotalPressure"
                || ptypes[pi] == "rotatingTotalPressure" || ptypes[pi] == "fanPressure")
            {
                const PatchFieldData<scalar>* d = findPatchEntry(pfd, p);
                const label first = static_cast<label>(cs.tpFaces.size());
                for (label i = 0; i < p.size; ++i)
                {
                    cs.tpFaces.push_back(k0 + i);
                    cs.tpP0.push_back(ref(d, i));
                    cs.tpGamma.push_back(d->gammaTP);
                    cs.tpRho.push_back(d->psiName == "none" ? 1 : 0);   // the rho form (milestone K)
                    cs.tpRhoU.push_back(d->totalUName == "rhoU" ? 1 : 0);
                }
                // the velocity its dynamic head reads, by name: U or the registered rhoU; any other name OpenFOAM looks up
                // and brae does not hand over
                if (d->totalUName != "U" && d->totalUName != "rhoU")
                    refuse("p patch '" + p.name + "' is `" + ptypes[pi] + "` on `U " + d->totalUName + "`; this solver "
                           "hands the dynamic head U or its registered rhoU (totalPressureFvPatchScalarField.C:233).");
                // U11: uniformTotalPressure's p0(t), rotatingTotalPressure's omega(t)
                if (ptypes[pi] == "rotatingTotalPressure" && cs.motion)
                    refuse("p patch '" + p.name + "' is `rotatingTotalPressure` on a moving mesh; this solver forms the "
                           "rotation on the face centres the mesh starts with.");
                // fanPressure: its p0 shifted by the curve at the patch's flow rate at every update (Case::TpFan); the
                // curve, direction and the dimensional form read by the shared collector, which refuses the rest by name
                if (ptypes[pi] == "fanPressure")
                {
                    if (cs.motion)
                        refuse("p patch '" + p.name + "' is `fanPressure` on a moving mesh; this solver forms its flow "
                               "rate from phi on a static mesh only.");
                    std::vector<DeviceSimpleSolver::FanPressure> fans;
                    try
                    {
                        fans = collectFanPressure(caseDir, dir, cs.patches);
                    }
                    catch (const std::exception& e)
                    {
                        refuse(e.what());
                    }
                    bool found = false;
                    for (const DeviceSimpleSolver::FanPressure& f : fans)
                    {
                        if (f.start == k0 && f.count == p.size)
                        {
                            // the curve's outOfBounds and interpolationScheme with it (TableBase.C:69-86)
                            Function1 curve = Function1::table(f.curve);
                            curve.setTableKeys(f.keys);
                            cs.tpFans.push_back(Case::TpFan{first, p.size, k0, f.dir, std::move(curve),
                                                            f.nonDimensional, f.nd});
                            found = true;
                        }
                    }
                    if (!found)
                        refuse("p patch '" + p.name + "' is `fanPressure`, whose fan curve was not found where this "
                               "solver reads it (fan_pressure.cuh, collectFanPressure).");
                }
                if (ptypes[pi] == "uniformTotalPressure" && d->hasP0Function1)
                {
                    cs.tpTimed.push_back(Case::TpTimed{first, p.size, d->p0Function1});
                }
                if (ptypes[pi] == "rotatingTotalPressure")
                {
                    const std::string who = "brae rhoCentralFoam: p patch '" + p.name + "' is `rotatingTotalPressure`: ";
                    Case::TpRotating r;
                    r.first = first;
                    r.Cf.assign(p.Cf.begin(), p.Cf.begin() + p.size);
                    try
                    {
                        r.omega = VectorFunction1::read(patchEntryDict(d->sourcePath, p.name, who), "omega", who);
                    }
                    catch (const std::exception& e)
                    {
                        refuse(e.what());
                    }
                    cs.tpRotating.push_back(std::move(r));
                }
            }
            // uniformDensityHydrostaticPressure: the formula on the patch's face centres, through the shared class
            if (ptypes[pi] == "uniformDensityHydrostaticPressure")
            {
                if (cs.motion)
                    refuse("p patch '" + p.name + "' is `uniformDensityHydrostaticPressure` on a moving mesh; this solver "
                           "sets its formula once, on the face centres the mesh starts with.");
                const PatchFieldData<scalar>* d = findPatchEntry(pfd, p);
                const std::unique_ptr<fvPatchField<scalar>> f = makePatchField<scalar>(p, *d);
                const auto* h = dynamic_cast<const UniformDensityHydrostaticPressurePatchField*>(f.get());
                if (!h)
                    refuse("p patch '" + p.name + "': the factory did not build the hydrostatic pressure.");
                const std::vector<scalar> v = h->hydrostaticValues();
                for (label i = 0; i < p.size; ++i)
                {
                    cs.uhFaces.push_back(k0 + i);
                    cs.uhValue.push_back(v[static_cast<std::size_t>(i)]);
                }
            }
            // syringePressure and plenumPressure: their state, read by the shared classes
            if (ptypes[pi] == "syringePressure" || ptypes[pi] == "plenumPressure")
            {
                if (cs.motion)
                    refuse("p patch '" + p.name + "' is `" + ptypes[pi] + "` on a moving mesh; this solver integrates its "
                           "state from phi, whose form relative to the moving faces is not verified here.");
                const PatchFieldData<scalar>* d = findPatchEntry(pfd, p);
                Case::PfState st;
                st.name = p.name;
                st.first = k0;
                st.count = p.size;
                std::unique_ptr<fvPatchField<scalar>> f;
                try
                {
                    PressureFamilyScope carried(carriesSyringePressure | carriesPlenumPressure, cs.startTime);
                    f = makePatchField<scalar>(p, *d);
                }
                catch (const std::exception& e)
                {
                    refuse(e.what());
                }
                if (const auto* sp = dynamic_cast<const SyringePressurePatchField*>(f.get()))
                {
                    st.syringe = true;
                    st.sy = sp->state();
                }
                else if (const auto* pp = dynamic_cast<const PlenumPressurePatchField*>(f.get()))
                {
                    st.pl = pp->state();
                    if (st.pl.hasRho)
                        refuse("p patch '" + p.name + "' is `plenumPressure` with `rho`; rhoCentralFoam's phi is a mass "
                               "flux, and OpenFOAM stops on it: \"The density must be not specified when using a mass "
                               "flux.\" (plenumPressureFvPatchScalarField.C:213-243)");
                }
                else
                {
                    refuse("p patch '" + p.name + "': the factory did not build the " + ptypes[pi] + ".");
                }
                cs.pfState.push_back(st);
            }
            if (isAdvectiveFamily(ptypes[pi]))
            {
                const PatchFieldData<scalar>* d = findPatchEntry(pfd, p);
                // the speed's form (deviceUpdateWaveTransmissive): 0 waveTransmissive, 1 advective, 2 acousticWaveTransmissive
                const label kind = ptypes[pi] == "waveTransmissive" ? 0 : (ptypes[pi] == "advective" ? 1 : 2);
                for (label i = 0; i < p.size; ++i)
                {
                    cs.wtFaces.push_back(k0 + i);
                    cs.wtFieldInf.push_back(d->advFieldInf);
                    cs.wtLInf.push_back(d->advLInf);
                    cs.wtGamma.push_back(d->gammaTP);
                    cs.wtKind.push_back(kind);
                    cs.wtSpeed.push_back(d->advSpeed);
                }
            }
            // maxwellSlipU (maxwellSlipUFvPatchVectorField.C:77-117): accommodationCoeff (0 < |a| <= 2, OpenFOAM's
            // check), Uwall, thermalCreep and curvature (default on), refValue and valueFraction when written with a
            // value (else refValue = value, valueFraction 1); the names it reads must be rhoCentralFoam's own
            if (Ut == "maxwellSlipU")
            {
                const std::string w = "U patch '" + p.name + "' is `maxwellSlipU`";
                const FoamDict* d = patchDict(Udict, p.name);
                const PatchFieldData<vector>* fd = findPatchEntry(Ufd, p);
                if (!d || !fd) refuse(w + ": its dictionary could not be read.");
                // an array of one type, not a braced list: CUDA 12.8's nvcc cannot deduce a list whose later entries are bare
                // braces ("cannot deduce type of range", the x86_64 build in CUDA 12.8, 2026-12-10); CUDA 13's can
                const std::pair<const char*, const char*> names[] = {{"T", "T"}, {"rho", "rho"}, {"psi", "thermo:psi"},
                                                                     {"mu", "thermo:mu"}, {"tauMC", "tauMC"}};
                for (const auto& nm : names)
                    if (d->wordOr(nm.first, nm.second) != nm.second)
                        refuse(w + " with " + nm.first + " `" + d->wordOr(nm.first, "") + "`; this port reads "
                               "rhoCentralFoam's own `" + nm.second + "`.");
                if (!d->found("accommodationCoeff")) refuse(w + " without accommodationCoeff (OpenFOAM requires it).");
                const scalar a = d->scalarOr("accommodationCoeff", 0);
                if (std::fabs(a) < kSMALL || std::fabs(a) > 2.0)
                    refuse(w + ": unphysical accommodationCoeff (maxwellSlipUFvPatchVectorField.C:94-104).");
                const vector Uw = uniformVector(d, "Uwall", w);
                const int creep = d->switchOr("thermalCreep", true) ? 1 : 0;
                const int curv = d->switchOr("curvature", true) ? 1 : 0;
                const bool both = fd->hasRefValue && fd->hasValueFraction && fd->hasValue;
                for (label i = 0; i < p.size; ++i)
                {
                    const std::size_t ii = static_cast<std::size_t>(i);
                    cs.msFaces.push_back(k0 + i);
                    cs.msAcc.push_back(a);
                    cs.msUwall.push_back(Uw);
                    cs.msCreep.push_back(creep);
                    cs.msCurv.push_back(curv);
                    const vector val = fd->valueUniform ? fd->uniformValue : fd->values[ii];
                    cs.msRef0.push_back(both ? (fd->refValueUniform ? fd->refValueUniformValue : fd->refValues[ii]) : val);
                    cs.msVf0.push_back(both ? (fd->vfUniform ? fd->vfUniformValue : fd->vfValues[ii]) : scalar(1));
                }
            }
            // smoluchowskiJumpT (smoluchowskiJumpTFvPatchScalarField.C:76-115): accommodationCoeff, Twall, gamma
            // (default 1.4); constructed with refValue = value, refGrad 0, valueFraction 0
            if (Ttypes[pi] == "smoluchowskiJumpT")
            {
                const std::string w = "T patch '" + p.name + "' is `smoluchowskiJumpT`";
                const FoamDict* d = patchDict(Tdict, p.name);
                if (!d) refuse(w + ": its dictionary could not be read.");
                // an array of one type, as maxwellSlipU's above (CUDA 12.8)
                const std::pair<const char*, const char*> names[] = {{"U", "U"}, {"rho", "rho"}, {"psi", "thermo:psi"},
                                                                     {"mu", "thermo:mu"}};
                for (const auto& nm : names)
                    if (d->wordOr(nm.first, nm.second) != nm.second)
                        refuse(w + " with " + nm.first + " `" + d->wordOr(nm.first, "") + "`; this port reads "
                               "rhoCentralFoam's own `" + nm.second + "`.");
                if (!d->found("accommodationCoeff")) refuse(w + " without accommodationCoeff (OpenFOAM requires it).");
                const scalar a = d->scalarOr("accommodationCoeff", 0);
                if (std::fabs(a) < kSMALL || std::fabs(a) > 2.0)
                    refuse(w + ": unphysical accommodationCoeff (smoluchowskiJumpTFvPatchScalarField.C:94-104).");
                const scalar Tw = uniformScalar(d, "Twall", w);
                const scalar g = d->scalarOr("gamma", 1.4);
                for (label i = 0; i < p.size; ++i)
                {
                    cs.sjFaces.push_back(k0 + i);
                    cs.sjAcc.push_back(a);
                    cs.sjTwall.push_back(Tw);
                    cs.sjGamma.push_back(g);
                }
            }
            // fixedMean on T (Case::fmT): a constant meanValue, the form the shared reader holds; any other refused by name.
            // fixedMeanOutletInlet the same, its faces switched by outletInlet's pos0(phi) on rhoCentralFoam's mass flux
            // (outletInletFvPatchField.C:113-127, phiName "phi" by default) where T's inletOutlet faces switch (cs.ioT)
            if (Ttypes[pi] == "fixedMean" || Ttypes[pi] == "fixedMeanOutletInlet")
            {
                const PatchFieldData<scalar>* d = findPatchEntry(Tfd, p);
                if (!d || !d->hasMeanValue || !d->meanValueForm.empty())
                    refuse("T patch '" + p.name + "' is `" + Ttypes[pi] + "` whose meanValue is "
                           + (d && !d->meanValueForm.empty() ? "a `" + d->meanValueForm + "` Function1"
                                                             : std::string("missing"))
                           + "; this solver holds a constant mean only.");
                const bool outletInlet = Ttypes[pi] == "fixedMeanOutletInlet";
                if (outletInlet && d->phiName != "phi")
                    refuse("T patch '" + p.name + "' is `fixedMeanOutletInlet` on `phi " + d->phiName + "`; this "
                           "solver switches it on its mass flux `phi`.");
                if (outletInlet && cs.motion)
                    refuse("T patch '" + p.name + "' is `fixedMeanOutletInlet` on a moving mesh: its switch on the "
                           "flux of the mesh's motion is not ported.");
                Case::FixedMeanT fm;
                fm.offset = k0;
                fm.n = p.size;
                fm.mean = d->meanValue;
                fm.outletInlet = outletInlet;
                cs.fmT.push_back(fm);
            }
            // uniformFixedValue on T with a `table`: its value is the table at runTime's value at every updateCoeffs
            // (uniformFixedValueFvPatchField.C:171-182), the first in a step Tw.evaluate() inside :265's
            // e.correctBoundaryConditions(); the e matrix's construction evaluates it again at the same time. The
            // factory builds it as the fixed value it is between updates (rhoCentralCreateFields_cpp.cu)
            if (Ttypes[pi] == "uniformFixedValue")
            {
                const PatchFieldData<scalar>* d = findPatchEntry(Tfd, p);
                if (d && d->hasUniformValueTable && d->unsupportedFunction1 == "table")
                {
                    cs.tTables.push_back(Case::TTable{k0, p.size, d->uniformValueTable});
                }
            }
            if (Ttypes[pi] == "totalTemperature")
            {
                const PatchFieldData<scalar>* d = findPatchEntry(Tfd, p);
                // gamma is required (totalTemperatureFvPatchScalarField.C:80, dict.get): the reader's default 1 ran here
                if (!d->gammaGiven)
                    refuse("T patch '" + p.name + "' is `totalTemperature`: Required entry 'gamma' missing "
                           "(totalTemperatureFvPatchScalarField.C:80, dict.get); OpenFOAM stops on it.");
                for (label i = 0; i < p.size; ++i)
                {
                    cs.ttFaces.push_back(k0 + i);
                    cs.ttT0.push_back(ref(d, i));
                    cs.ttGamma.push_back(d->gammaTP);
                }
            }
            // the thermal conditions (thermal_patch_fields.cuh), each with its own entry read again. The kappa and alpha
            // the CUDA arm hands them are constTransport's laminar ones, Cp (mu/Pr + 0) and CpByCpv (mu/Pr + 0)
            // (heThermo.C:847-864, :882-899): sutherland's and janaf's are T_b-dependent and a RAS model's alphat_b is
            // the model's, none of which this port reads there
            if (sharedThermalT(Ttypes[pi]))
            {
                const std::string w = "T patch '" + p.name + "' is `" + Ttypes[pi] + "`";
                if (cs.ras)
                    refuse(w + " under a RAS model: its kappaEff and alphaEff take the model's alphat_b (heThermo.C:"
                           "847-864), which this port does not hand the condition; it runs on a laminar case.");
                if (cs.gas.sutherland || cs.gas.janaf)
                    refuse(w + " with sutherland transport or janaf thermo: its kappaEff is Cp(T_b)(alpha_b + alphat_b) "
                           "at the patch's own T (heThermo.C:847-864); this port carries constTransport with hConst.");
                const PatchFieldData<scalar>* d = findPatchEntry(Tfd, p);
                if (!d)
                {
                    refuse(w + ": its entry could not be read again.");
                }
                std::vector<scalar> v(static_cast<std::size_t>(p.size), scalar(1));
                if (d->hasValue)
                {
                    v = d->valueUniform ? std::vector<scalar>(static_cast<std::size_t>(p.size), d->uniformValue)
                                        : d->values;
                }
                cs.thermal.push_back(readThermalPatch(*d, p, k0, v));
                // rhoCentralFoam carries no radiation model, so nothing registers qr and OpenFOAM's lookup of it stops the
                // run (lookupPatchField, e.g. externalWallHeatFluxTemperatureFvPatchScalarField.C:317-321): refused by name
                for (const std::string* q : {&cs.thermal.back().qrName, &cs.thermal.back().qrNbrName})
                {
                    if (*q != "none")
                    {
                        refuse(w + ": it adds the radiative flux `" + *q + "`, which no radiation model of rhoCentralFoam "
                               "provides; brae carries qr and qrNbr none here.");
                    }
                }
                // the coupled ones name their neighbour by the mesh patch (resolveThermalPairs, after this loop)
                cs.thermal.back().patchIndex = static_cast<label>(pi);
            }
        }
        // milestone K: movingWallVelocity's faces (a fixedValue the motion sets) and pressureInletOutletVelocity
        // (directionMixed on rhoCentralFoam's phi; a tangentialVelocity is its refValue, the shared factory's, as the
        // rotating form's is)
        if (Ut == "movingWallVelocity")
            for (label i = 0; i < p.size; ++i) cs.mwFaces.push_back(k0 + i);
        // ...and fixedNormalInletOutletVelocity, the same shared update (deviceUpdatePressureInletOutletVelocity, its
        // piovMask 2 and 3): a directionMixed whose valueFraction is n n, plus neg(phi) (I - n n) with fixTangentialInflow
        // (fixedNormalInletOutletVelocityFvPatchVectorField.C:155-177), switched on rhoCentralFoam's `phi`
        // ...and rotatingPressureInletOutletVelocity, pressureInletOutletVelocity with the rotation's refValue (piovRef)
        if (Ut == "pressureInletOutletVelocity" || Ut == "fixedNormalInletOutletVelocity"
            || Ut == "rotatingPressureInletOutletVelocity")
        {
            const PatchFieldData<vector>* fd = findPatchEntry(Ufd, p);
            if (fd && fd->phiName != "phi")
                refuse("U patch '" + p.name + "' is `" + Ut + "` on `phi " + fd->phiName + "`; this "
                       "stage switches it on rhoCentralFoam's mass flux `phi`.");
            cs.piovU = true;
        }
        if (Ut == "permeableAlphaPressureInletOutletVelocity")
        {
            const PatchFieldData<vector>* fd = findPatchEntry(Ufd, p);
            const std::string alphaName = (fd && !fd->vhAlphaName.empty()) ? fd->vhAlphaName : std::string("none");
            if (alphaName != "none")
            {
                refuse("U patch '" + p.name + "' is `permeableAlphaPressureInletOutletVelocity` with `alpha " + alphaName
                       + "`, a phase fraction this single-phase solver does not have: OpenFOAM's updateCoeffs looks it "
                       "up (pressurePermeableAlphaInletOutletVelocityFvPatchVectorField.C:160-163) and fails the same "
                       "way. `alpha none` (the default) is the form this solver runs.");
            }
            if (fd && fd->flowRateRhoName != "rho")
            {
                refuse("U patch '" + p.name + "' is `permeableAlphaPressureInletOutletVelocity` on `rho "
                       + fd->flowRateRhoName + "`; under this solver's mass flux its refValue divides by rho's patch "
                       "field (.C:142-147), and this port takes the solver's own `rho`.");
            }
            if (cs.motion)
            {
                refuse("U patch '" + p.name + "' is `permeableAlphaPressureInletOutletVelocity` on a moving mesh: the "
                       "motion's U.correctBoundaryConditions() updates it on the step before's phi, which this port "
                       "has not gated.");
            }
            for (label i = 0; i < p.size; ++i)
            {
                cs.permFaces.push_back(k0 + i);
            }
        }
        // flowRateInletVelocity: the volumetric form's value is set once, at the first :232; the mass form (massFlowRate
        // with rho not none) divides by the registered rho's patch values at every updateCoeffs
        // (flowRateInletVelocityFvPatchVectorField.C:194-195, :215-220), which the CUDA arm does at every :232; with
        // extrapolateProfile the factory builds the scaled profile (ScaledProfileVelocityPatchField), updated there too
        // A `rho <name>` other than rho or none is the factory's (flowRateDensity): a name this solver does not
        // register takes the constant rhoInlet (.C:223-233), built as the volumetric form at the rate F/rhoInlet, and a
        // registered one other than rho is refused there
        if (Ut == "flowRateInletVelocity")
        {
            cs.frU = true;
        }
        if (isFluxDrivenU(Ut) || Ut == "partialSlip" || Ut == "fixedNormalSlip" || isMappedFamilyU(Ut)
            || isGenericUpdateU(Ut))
        {
            cs.deviceOnlyU.push_back(p.name + " (" + Ut + ")");
        }
        // the opening baffles (rhoCentralStep.cu, updateActiveBaffles): what the port does not carry, refused by name.
        // The coupled pair under them refuses LTS, RAS, a moving mesh and a cyclicACMI too (above); these name the
        // baffle
        if (Ut == "activeBaffleVelocity" || Ut == "activePressureForceBaffleVelocity")
        {
            const std::string w = "U patch '" + p.name + "' is `" + Ut + "`";
            if (cs.motion)
                refuse(w + " on a moving mesh: activePressureForceBaffleVelocity takes its starting areas again at "
                       "every update there (activePressureForceBaffleVelocityFvPatchVectorField.C:325-337), and this "
                       "port splits the mesh's areas as read.");
            if (cs.lts)
                refuse(w + " with ddtSchemes localEuler: the open fraction moves by deltaT/openingTime "
                       "(activeBaffleVelocityFvPatchVectorField.C:251-260), runTime's deltaT, which a local-time-step "
                       "run does not set; not ported.");
            if (cs.ras)
                refuse(w + " under a RAS model: the closure's gradients, wall distance and wall functions hold the "
                       "areas as read, and this port refreshes the laminar step's only.");
            for (const FvPatch& q : cs.patches)
                if (q.type == "cyclicACMI")
                    refuse(w + " on a mesh with the cyclicACMI '" + q.name + "': its areas are scaled by their overlap "
                           "(cyclicACMIPolyPatch.C:98-132, 187-240), which this port does not compose with the "
                           "baffle's split.");
            // p's and T's conditions on the wall: the plain ones, whose updates read none of the areas the baffle
            // moves. Another could hold its own copy of the wall's areas (outletMachNumberPressure's magSf, the thermal
            // conditions' heat-flux sums), which the baffle's update would leave behind
            const auto plain = [](const std::string& t)
            {
                return t == "zeroGradient" || t == "fixedValue" || t == "fixedGradient" || t == "mixed"
                    || t == "uniformFixedValue";
            };
            if (!plain(ptypes[pi]) || !plain(Ttypes[pi]))
                refuse(w + " with p `" + ptypes[pi] + "` and T `" + Ttypes[pi] + "` on its wall: this port carries "
                       "the baffle's wall with zeroGradient, fixedValue, fixedGradient, mixed or uniformFixedValue on "
                       "p and T, whose updates read none of the areas the baffle moves.");
        }
        if (Ttypes[pi] == "outletMappedUniformInletHeatAddition")
        {
            cs.deviceOnlyT.push_back(p.name + " (" + Ttypes[pi] + ")");
        }
        // the internal-value pair writes U's cells at :232, which an inviscid run's energy reads at :264 (e = rhoE/rho -
        // 0.5 magSqr(U)); this solver's fused cell update (rhoCentralCellUpdate.cuh) has formed e before :232
        if (!cs.viscous && (Ut == "mappedFixedInternalValue" || Ut == "mappedFixedPushedInternalValue"))
        {
            refuse("U patch '" + p.name + "' is `" + Ut + "` on an inviscid run: its write into the patch's cells at "
                   "U.correctBoundaryConditions() (rhoCentralFoam.C:232) reaches the energy at :264, which this solver's "
                   "fused cell update forms before :232. Ported on a viscous run, where the U solve reads the write.");
        }
        // fixedShearStress divides by nuEff_b (fixedShearStressFvPatchVectorField.C:118-123), mu_b/rho_b on an inviscid
        // case's mu of 0: OpenFOAM's value is then not finite
        if (Ut == "fixedShearStress" && !cs.viscous)
            refuse("U patch '" + p.name + "' is `fixedShearStress` on an inviscid case (transport mu 0): its value "
                   "tau0/(deltaCoeffs*nuEff_b) divides by nuEff_b = 0 (fixedShearStressFvPatchVectorField.C:118-123).");
        // pressurePIDControlInletVelocity under this solver's mass flux weights its target by rho =
        // gSum(rho_b*magSf)/gSum(magSf) of the field `rho` names (pressurePIDControlInletVelocityFvPatchVectorField.C:
        // 240-247); `none`, the default, is OpenFOAM's failed lookup, and another name another field
        if (Ut == "pressurePIDControlInletVelocity")
        {
            const PatchFieldData<vector>* fd = findPatchEntry(Ufd, p);
            const FoamDict ud = readDict(dir + "/U");
            const FoamDict* bf = ud.subDict("boundaryField");
            const FoamDict* pd = bf ? bf->subDict(p.name) : nullptr;
            const std::string rhoName = pd ? pd->wordOr("rho", "none") : std::string("none");
            if (rhoName != "rho")
                refuse("U patch '" + p.name + "' is `pressurePIDControlInletVelocity` with `rho " + rhoName + "`; under "
                       "rhoCentralFoam's mass flux its updateCoeffs looks the density up by that name (.C:244-246), and "
                       "this solver registers `rho` only.");
            if (fd && fd->phiName != "phi")
                refuse("U patch '" + p.name + "' is `pressurePIDControlInletVelocity` on `phi " + fd->phiName + "`; "
                       "this solver hands it its mass flux `phi`.");
            if (cs.lts)
                refuse("U patch '" + p.name + "' is `pressurePIDControlInletVelocity` under ddtSchemes localEuler: its "
                       "transient branch takes the time's deltaT (.C:220, :299-306), which a local time step does not "
                       "have; not ported.");
        }
        cs.turbulentInletU = cs.turbulentInletU || Ut == "turbulentDFSEMInlet" || Ut == "turbulentDigitalFilterInlet"
                          || Ut == "turbulentInlet";
        cs.Tgradient = cs.Tgradient || Ttypes[pi] == "fixedGradient";
        // the thermal conditions are mixed on T between updates, inletOutletTotalTemperature an inletOutlet
        const bool thermalT = sharedThermalT(Ttypes[pi]);
        const bool thermalIo = Ttypes[pi] == "inletOutletTotalTemperature";
        cs.Tmixed = cs.Tmixed || Ttypes[pi] == "mixed" || (thermalT && !thermalIo);
        // freestream: an inletOutlet to freestreamValue (freestreamFvPatchField.C), or to its freestreamBC's values
        // (:76-77, 178-182), which the factory evaluates (makeFreestreamBC): a fixedValue, or a timeVaryingMappedFixedValue
        // of one boundaryData time; a time table is refused there, this solver not claiming it (freestreamBCTableFields)
        cs.fsU = cs.fsU || Ut == "freestreamVelocity";
        cs.fsP = cs.fsP || ptypes[pi] == "freestreamPressure";
        // outletMachNumberPressure on p and supersonicFreestream on U: their entries through the shared classes
        // (mach_number_patch_fields.cuh), the faces' areas and unit normals of the static mesh
        if ((ptypes[pi] == "outletMachNumberPressure" || Ut == "supersonicFreestream") && cs.motion)
            refuse("patch '" + p.name + "' is `" + (Ut == "supersonicFreestream" ? Ut : ptypes[pi]) + "` on a moving mesh; "
                   "this solver takes its areas and normals from the mesh it starts with.");
        if (ptypes[pi] == "outletMachNumberPressure")
        {
            std::unique_ptr<fvPatchField<scalar>> f;
            try
            {
                PressureFamilyScope carried(carriesOutletMachNumber, cs.startTime);
                f = makePatchField<scalar>(p, *findPatchEntry(pfd, p));
            }
            catch (const std::exception& e)
            {
                refuse(e.what());
            }
            const auto* om = dynamic_cast<const OutletMachNumberPressurePatchField*>(f.get());
            if (!om)
                refuse("p patch '" + p.name + "': the factory did not build the outletMachNumberPressure.");
            cs.ompP.push_back(Case::OmpPatch{p.name, k0, p.size, om->coeffs(),
                                             std::vector<scalar>(p.magSf.begin(), p.magSf.begin() + p.size)});
        }
        if (Ut == "supersonicFreestream")
        {
            std::unique_ptr<fvPatchField<vector>> f;
            try
            {
                GenericUpdateScope carried(carriesSupersonicFreestream);
                f = makePatchField<vector>(p, *findPatchEntry(Ufd, p));
            }
            catch (const std::exception& e)
            {
                refuse(e.what());
            }
            const auto* ss = dynamic_cast<const SupersonicFreestreamPatchField*>(f.get());
            if (!ss)
                refuse("U patch '" + p.name + "': the factory did not build the supersonicFreestream.");
            cs.ssfU.push_back(Case::SsfPatch{p.name, k0, p.size, ss->coeffs(),
                                             std::vector<vector>(p.nf.begin(), p.nf.begin() + p.size),
                                             std::vector<label>(p.faceCells.begin(), p.faceCells.begin() + p.size)});
        }
        const bool io[3] = {Ut == "inletOutlet" || Ut == "freestream" || Ut == "atmBoundaryLayerInletVelocity",
                            ptypes[pi] == "inletOutlet" || ptypes[pi] == "outletInlet",
                            Ttypes[pi] == "inletOutlet" || thermalIo || Ttypes[pi] == "fixedMeanOutletInlet"};
        cs.ioU = cs.ioU || io[0];
        cs.ioP = cs.ioP || io[1];
        cs.ioT = cs.ioT || io[2];
        for (label i = 0; i < p.size; ++i)
        {
            const label k = k0 + i;
            cs.bInletOutlet[k] = (io[0] || io[1] || io[2]) ? 1 : 0;
            cs.bIoStartsOn[k] = (Ut == "atmBoundaryLayerInletVelocity") ? 1 : 0;
            cs.bRhoConstraint[k] = isTransformConstraint(p.type) ? 1 : 0;
            cs.bTseedOwn[k] = (isTransformConstraint(Ttypes[pi]) || Ttypes[pi] == "slip") ? 1 : 0;
            if (Ut == "wedge")
            {
                cs.bUTransform[k] = transformRotate;
                cs.bUR[k] = faceT;
            }
            else if (Ut == "symmetryPlane" || Ut == "symmetry" || Ut == "slip")
            {
                cs.bUTransform[k] = transformMirror;
                // symmetryPlane: the patch's one normal; symmetry and slip: patch().nf() = Sf/magSf per face
                cs.bUR[k] = mirrorTensor(Ut == "symmetryPlane" ? nPlane : p.nf[i]);
            }
        }
        k0 += p.size;
    }
    // the coupled thermal conditions' pairs (thermal_coupling.cuh, the mapped family's sampler): each side's neighbour
    // entry, face map and first face in the flat boundary arrays, which skip the coupled patches (cs.coupledPatch)
    const bool coupledThermal = std::any_of(cs.thermal.begin(), cs.thermal.end(), [](const ThermalPatch& tp)
    {
        return isCoupledThermalKind(tp.kind);
    });
    if (coupledThermal)
    {
        std::vector<label> first(cs.patches.size(), 0);
        label kf = 0;
        for (std::size_t pi = 0; pi < cs.patches.size(); ++pi)
        {
            first[pi] = kf;
            if (!cs.coupledPatch(pi))
            {
                kf += cs.patches[pi].size;
            }
        }
        resolveThermalPairs(cs.thermal, cs.m, cs.g, cs.patches, first, "rhoCentralFoam");
    }
    // kappaMethod lookup of a field other than T: the fields this solver registers at :265 and at the e matrix's
    // construction, whose patch values rhoCentralStep's updateThermalPatches hands in as the registry holds them there
    // (unit VFUT). The registry at :265 (MEASURED, local OpenFOAM v2412 on the bc_rows rcf fixture, laminar,
    // objectRegistry debug): T, e, p, rho, rhoE, rho_0, rhoE_0, thermo:psi, thermo:mu, thermo:alpha, rPsi, c, muEff. e,
    // rhoE and rhoE_0 as OpenFOAM holds them at each update, the viscous and the inviscid step alike (unit VFUE): e
    // what the patch last held where :265's pass has not reached it (mixedEnergy ignores :264's assignment), its
    // evaluate where it has, :265-266's at the e matrix; rhoE :281's (:267's inviscid) of the step before at :265 and
    // :267's at the e matrix; rhoE_0 the copy :257 stored, at both. Every other name the solver does not register is
    // refused here
    checkThermalKappaLookup(cs.thermal,
                            {"p", "rho", "rho_0", "thermo:psi", "thermo:mu", "thermo:alpha", "muEff", "rPsi", "c", "e",
                             "rhoE", "rhoE_0"},
                            "rhoCentralFoam");
    // maxwellSlipU's thermal creep takes fvc::grad(T) (maxwellSlipUFvPatchVectorField.C:170-180), the scheme named
    // grad(T); the device forms it Gauss linear (rhoCentralSlipBCs.cu, updateMaxwell) and it was never checked
    if (std::find(cs.msCreep.begin(), cs.msCreep.end(), 1) != cs.msCreep.end()
        && schemeStatement(caseDir, "gradSchemes", "grad(T)") != "Gauss linear")
        refuse("gradSchemes resolves grad(T) to `" + schemeStatement(caseDir, "gradSchemes", "grad(T)") + "`; maxwellSlipU's "
               "thermal creep takes fvc::grad(T) (maxwellSlipUFvPatchVectorField.C:170-180) and this port computes it "
               "Gauss linear only.");
    // a plain mixed T beside smoluchowskiJumpT: both are mixedEnergy on e, and the e corrector takes one refValue buffer
    // (the slip walls' own, rhoCentralSlipBCs.cu); the two together are not ported
    if (cs.Tmixed && !cs.sjFaces.empty())
        refuse("T has a mixed patch (`mixed`, or a thermal condition built as one) beside smoluchowskiJumpT: both are "
               "mixedEnergy on e, and this port fills the e corrector's refValue from one of them only.");
    // the surface-normal and rotating-wall velocities are formed once from the patch geometry as read (fv_patch_field.cuh)
    if (cs.motion)
        for (std::size_t pi = 0; pi < cs.patches.size(); ++pi)
            if (Utypes[pi] == "rotatingWallVelocity" || Utypes[pi] == "translatingWallVelocity"
                || Utypes[pi] == "surfaceNormalFixedValue" || isFluxDrivenU(Utypes[pi]) || Utypes[pi] == "partialSlip"
                || isGenericUpdateU(Utypes[pi])
                || Utypes[pi] == "fixedNormalSlip"
                || Utypes[pi] == "uniformNormalFixedValue" || Utypes[pi] == "flowRateInletVelocity" || Utypes[pi] == "freestreamVelocity"
                || ptypes[pi] == "freestreamPressure" || isMappedFamilyU(Utypes[pi])
                || Ttypes[pi] == "outletMappedUniformInletHeatAddition"
                // ...and the coupled thermal conditions, whose pair's face map is resolved once (resolveThermalPairs)
                || isThermalCouplingType(Ttypes[pi]))
                refuse("patch '" + cs.patches[pi].name + "' (U " + Utypes[pi] + ", p " + ptypes[pi] + ") on a moving "
                       "mesh: the value or valueFraction is formed from the patch normals as read; not ported with "
                       "mesh motion.");
    // the advective family's update has its own localEuler branch (advectiveFvPatchField.C:233-256, :289-306: alpha from
    // the patch's rDeltaT), which milestone H did not port
    if (cs.lts && !cs.wtFaces.empty())
        refuse("waveTransmissive with ddtSchemes localEuler (or advective, or acousticWaveTransmissive): the advective "
               "boundary's local-time-step branch (advectiveFvPatchField.C:233-256, rDeltaT on the patch) is not ported.");
    // ...and takes its form from the scheme p's own name looks up, mesh.ddtScheme("p") (advectiveFvPatchField.C:180-183),
    // which no term of rhoCentralFoam's builds: Euler's and CrankNicolson's form is ported (:209-220, :269-278);
    // backward's reads p.oldTime().oldTime()'s patch values (:222-232), which this solver does not keep; any other scheme
    // is OpenFOAM's FatalError (:257-265, :307-315)
    if (!cs.lts && !cs.wtFaces.empty())
    {
        const std::string ddtP = schemeStatement(caseDir, "ddtSchemes", "p");
        const std::string word = ddtP.substr(0, ddtP.find(' '));
        if (word != "Euler" && word != "CrankNicolson")
            refuse("waveTransmissive, advective or acousticWaveTransmissive on p under the ddt scheme `" + ddtP + "` (the "
                   "entry p's name looks up). OpenFOAM's advective forms Euler, CrankNicolson, backward and localEuler "
                   "and stops on any other (advectiveFvPatchField.C:257-265); this solver ports the Euler and "
                   "CrankNicolson form only.");
    }
    // mesh motion (milestone K) with what its port has not gated, by name
    if (cs.motion)
    {
        if (cs.lts)
            refuse("a dynamicMeshDict with ddtSchemes localEuler: rhoCentralFoam then never calls mesh.update() "
                   "(rhoCentralFoam.C:89-97, `if (!LTS)`), the mesh stands still; not ported.");
        for (std::size_t pi = 0; pi < cs.patches.size(); ++pi)
            if (cs.patches[pi].type == "symmetryPlane" || cs.patches[pi].type == "symmetry"
                || Utypes[pi] == "slip")
                refuse("patch '" + cs.patches[pi].name + "' (" + cs.patches[pi].type + ", U " + Utypes[pi] + ") on a moving "
                       "mesh: the mirror its transform takes is built once from the mesh as read; not ported with "
                       "mesh motion.");
        if (cs.slipWalls())
            refuse("maxwellSlipU or smoluchowskiJumpT on a moving mesh is not ported.");
        if (cs.ras)
            refuse("a RAS model on a moving mesh is not ported (the wall distance and the closure's geometry are "
                   "built once).");
        if (!cs.wtFaces.empty())
            refuse("waveTransmissive, advective or acousticWaveTransmissive on a moving mesh is not ported.");
    }
    // a coupled pair (the translational cyclic family) with what its port has not gated, by name: each reads the
    // neighbour across the pair where this port carries it for the central fluxes, the limiters' gradients, the
    // viscous correctors and the divergence only
    if (cs.coupled)
    {
        std::string pairs;
        for (std::size_t pi = 0; pi < cs.patches.size(); ++pi)
            if (cs.coupledPatch(pi)) pairs += (pairs.empty() ? "'" : ", '") + cs.patches[pi].name + "'";
        const std::string w = "the coupled patch(es) " + pairs + " with ";
        if (cs.motion)
            refuse(w + "a moving mesh: the pair's geometry (weights, deltas, its mesh flux) is built once from the mesh "
                   "as read; not ported with mesh motion.");
        if (cs.lts)
            refuse(w + "ddtSchemes localEuler: setRDeltaT.H's fvc::smooth spreads rDeltaT across faces "
                   "(fvcSmooth/FaceCellWave), which this port does not carry across the pair.");
        if (cs.ras)
            refuse(w + "a RAS model: the closure's gradients, wall distance and transport equations are not carried "
                   "across the pair in rhoCentralFoam.");
        cs.pairs = coupledPairs(cs, amis);
        // fixedJump and uniformJump on T across a cyclic, and fixedJumpAMI and uniformJumpAMI across a cyclicAMI
        // (Case::TJump): the owner's entries, as OpenFOAM reads them; and fan and porousBafflePressure across a cyclic,
        // whose jump the arm forms from the pair's flux
        for (const CyclicInterface& c : cs.pairs)
        {
            const std::size_t pi = static_cast<std::size_t>(c.patch);
            const std::string& t = Ttypes[pi];
            const bool overAmi = t == "fixedJumpAMI" || t == "uniformJumpAMI";
            const bool fluxJump = t == "fan" || t == "porousBafflePressure";
            if (t != "fixedJump" && t != "uniformJump" && !overAmi && !fluxJump)
                continue;
            const FvPatch& p = cs.patches[pi];
            const std::string w = "T patch '" + p.name + "' (" + t + ")";
            const std::size_t ni = static_cast<std::size_t>(c.nbrPatch);
            if (c.nbrPatch < 0 || Ttypes[ni] != t)
                refuse(w + ": its neighbour patch's T is not the same jump; a pair whose two sides differ is not "
                       "ported.");
            // cyclicPolyPatch::owner() and cyclicAMIPolyPatch::owner() (cyclicAMIPolyPatch.C:967-970): index() <
            // neighbPatchID(); only the owner reads its entries (fixedJumpFvPatchField.C:83-91,
            // uniformJumpFvPatchField.C:73-76, fixedJumpAMIFvPatchField.C:69-72, uniformJumpAMIFvPatchField.C:70-73)
            if (pi > ni)
                continue;
            const PatchFieldData<scalar>* d = findPatchEntry(Tfd, p);
            // fixedJump's relaxation and floor; fixedJumpAMI reads neither
            if (!overAmi && (d->hasJumpRelax || d->hasMinJump))
                refuse(w + " sets `relax` or `minJump`: fixedJump's relaxation of the jump and its floor "
                       "(fixedJumpFvPatchField.C:136-213) are not ported.");
            if (!d->baffleUnsupported.empty())
                refuse(w + " has " + d->baffleUnsupported + ", which is not ported.");
            Case::TJump j;
            j.patch = pi;
            j.nbrPatch = ni;
            if (overAmi)
            {
                // the other side's jump() is the owner's AMI-interpolated onto it (fixedJumpAMIFvPatchField.C:115-131):
                // its stencil over the owner's faces, the neighbour patch's own AMI side (interpolateToTarget's
                // addressing, which brae builds per direction)
                const auto other = std::find_if(amis.begin(), amis.end(),
                                                [&](const AMIInterface& a) { return a.patch == c.nbrPatch; });
                if (other == amis.end() || other->nbrFace.size() != other->nbrCell.size()
                    || other->srcOffset.size() != other->ownCell.size() + 1
                    || other->ownCell.size() != static_cast<std::size_t>(cs.patches[ni].size))
                    refuse(w + ": the neighbour side's AMI stencil carries no face addressing, which its "
                           "interpolation of the owner's jump reads.");
                j.ami = true;
                j.nbrOff = other->srcOffset;
                j.nbrFace = other->nbrFace;
                j.nbrW = other->weight;
            }
            if (t == "fixedJump" || t == "fixedJumpAMI")
            {
                if (!d->hasJump)
                    refuse(w + " has no `jump`, which OpenFOAM reads MUST_READ on the owner side "
                           "(fixedJumpFvPatchField.C:87, fixedJumpAMIFvPatchField.C:71).");
                const std::size_t nf = static_cast<std::size_t>(p.size);
                if (!d->jumpIsUniform && d->jumpValues.size() != nf)
                    refuse(w + " has a `jump` of " + std::to_string(d->jumpValues.size()) + " values on a patch of "
                           + std::to_string(nf) + " faces.");
                j.jump = d->jumpIsUniform ? std::vector<scalar>(nf, d->jumpUniform) : d->jumpValues;
            }
            else if (fluxJump)
            {
                // the update OpenFOAM makes at e.correctBoundaryConditions() (rhoCentralFoam.C:265) and at the e
                // matrix's construction (:277; fvMatrix.C:396): energyJump's Tbp.evaluate() runs T's updateCoeffs
                // (energyJumpFvPatchScalarField.C:117-118), on this step's phi (:195) and rho's patch value after the
                // density solve (:224, its correctBoundaryConditions). The arm forms it at :277, where its cells hold that
                // rho; an inviscid case has only :265, inside the fused cell update that forms rho, T and p together
                if (!cs.viscous)
                    refuse(w + " in an inviscid case (mu 0): its update at rhoCentralFoam.C:265 reads rho's patch value "
                           "after the density solve (:224), which the inviscid arm's fused cell update does not hold "
                           "apart from the old T and p that energyJump reads there; it is ported on a viscous case "
                           "(the e matrix's construction, :277).");
                if (d->phiName != "phi")
                    refuse(w + " names `phi " + d->phiName + "`; rhoCentralFoam's flux is `phi`, the mass flux of "
                           "rhoCentralFoam.C:195.");
                if (!d->flowRateRhoName.empty() && d->flowRateRhoName != "rho")
                    refuse(w + " names `rho " + d->flowRateRhoName + "`; under the mass flux it divides by the patch "
                           "value of the field it names (fanFvPatchFields.C:60-64, porousBafflePressureFvPatchField.C:"
                           "141-144), and rhoCentralFoam's density is `rho` (createFields.H:27-38).");
                // without `value` the constructor evaluates the patch, whose update looks up `phi` before
                // rhoCentralFoam creates it (createFields.H:90): OpenFOAM stops there
                if (!d->hasValue)
                    refuse(w + " has no `value`; OpenFOAM's constructor then evaluates the patch before `phi` exists "
                           "(fanFvPatchField.C:123-126, porousBafflePressureFvPatchField.C:68-74) and stops.");
                if (t == "fan")
                {
                    if (!d->fanUnsupported.empty())
                        refuse(w + " has " + d->fanUnsupported + ", which is not ported.");
                    if (!d->hasFanJumpTable)
                        refuse(w + " has no `jumpTable`, which OpenFOAM reads on the owner side "
                               "(fanFvPatchField.C:118-121).");
                    // every operating mode runs (fanOperatingMode, the factory's FanCurve): nonDimensional reads rpm
                    // and dm at this step's time, which updateFluxJumps hands the curve (unit VFUT). `nonDimensional
                    // yes; uniformJump yes` ends in uniformVelocity (fanFvPatchField.C:93-106), which the refusal of
                    // the older switch alone stopped here before
                    j.fan = true;
                }
                else
                {
                    if (!d->hasBaffleD || !d->hasBaffleI || !d->hasBaffleLength)
                        refuse(w + " needs `D`, `I` and `length`; OpenFOAM reads all three without a default "
                               "(porousBafflePressureFvPatchField.C:63-65).");
                    // nu(patchi) = mu_b/rho_b (CompressibleTurbulenceModel.H:127-131), mu_b the thermo's mu on the pair
                    // as its last thermo.correct() left it: constTransport's mu everywhere, sutherland's mu(T_b)
                    if (cs.gas.sutherland)
                        refuse(w + " under sutherland transport: its D term reads the thermo's mu on the pair, mu(T_b) of "
                               "the last thermo.correct() (hePsiThermo.C:97-136), which is not ported; constTransport's "
                               "is.");
                    j.porous = true;
                }
            }
            else
            {
                if (!d->fanUnsupported.empty())
                    refuse(w + " has " + d->fanUnsupported + ", which is not ported.");
                if (!d->hasFanJumpTable)
                    refuse(w + " has no `jumpTable`, which OpenFOAM reads on the owner side "
                           "(uniformJumpFvPatchField.C:73-76, uniformJumpAMIFvPatchField.C:70-73).");
                j.uniform = true;
                j.table = d->fanJumpTable;
            }
            cs.tJumps.push_back(std::move(j));
        }
        // fan on p and swirlFanVelocity on U across a cyclic (Case::pairFans, Case::swirls): the owner's entries, and
        // for the fan each side's `value`, p's patch values until the first p.correctBoundaryConditions() (:287)
        for (const CyclicInterface& c : cs.pairs)
        {
            const std::size_t pi = static_cast<std::size_t>(c.patch);
            const bool fan = ptypes[pi] == "fan";
            const bool swirl = Utypes[pi] == "swirlFanVelocity";
            if (!fan && !swirl)
                continue;
            const FvPatch& p = cs.patches[pi];
            const std::size_t ni = static_cast<std::size_t>(c.nbrPatch);
            if (fan && (c.nbrPatch < 0 || ptypes[ni] != "fan"))
                refuse("p patch '" + p.name + "' (fan): its neighbour patch's p is not a fan; a pair whose two sides "
                       "differ is not ported.");
            if (swirl && (c.nbrPatch < 0 || Utypes[ni] != "swirlFanVelocity"))
                refuse("U patch '" + p.name + "' (swirlFanVelocity): its neighbour patch's U is not a swirlFanVelocity; "
                       "a pair whose two sides differ is not ported.");
            // the owner, index() < neighbPatchID(), reads the entries (fixedJumpFvPatchField.C:83-91)
            if (pi > ni)
                continue;
            if (fan)
            {
                const std::string w = "p patch '" + p.name + "' (fan)";
                const PatchFieldData<scalar>* d = findPatchEntry(pfd, p);
                const PatchFieldData<scalar>* dn = findPatchEntry(pfd, cs.patches[ni]);
                // p.correctBoundaryConditions() (:287) runs the fan's update on this step's phi (:195) and rho's patch
                // value after the density solve (:224); the inviscid arm's fused cell update forms rho, T and p together
                // and does not hold that rho apart (as for the fan on T)
                if (!cs.viscous)
                    refuse(w + " in an inviscid case (mu 0): its update at rhoCentralFoam.C:287 reads rho's patch value "
                           "after the density solve (:224), which the inviscid arm's fused cell update does not hold "
                           "apart; it is ported on a viscous case.");
                if (d->hasJumpRelax || d->hasMinJump)
                    refuse(w + " sets `relax` or `minJump`: fixedJump's relaxation of the jump and its floor "
                           "(fixedJumpFvPatchField.C:136-213) are not ported.");
                if (!d->fanUnsupported.empty())
                    refuse(w + " has " + d->fanUnsupported + ", which is not ported.");
                if (!d->hasFanJumpTable)
                    refuse(w + " has no `jumpTable`, which OpenFOAM reads on the owner side (fanFvPatchField.C:118-121).");
                // every operating mode runs, nonDimensional at this step's time (updatePairFanPressure), unit VFUT
                if (d->phiName != "phi")
                    refuse(w + " names `phi " + d->phiName + "`; rhoCentralFoam's flux is `phi`, the mass flux of "
                           "rhoCentralFoam.C:195.");
                if (!d->flowRateRhoName.empty() && d->flowRateRhoName != "rho")
                    refuse(w + " names `rho " + d->flowRateRhoName + "`; under the mass flux it divides by the patch "
                           "value of the field it names (fanFvPatchFields.C:60-64), and rhoCentralFoam's density is "
                           "`rho` (createFields.H:27-38).");
                // each side's `value` (readValueEntry); without one the constructor evaluates the patch, whose update
                // looks up `phi` before rhoCentralFoam creates it (createFields.H:90), and OpenFOAM stops
                const auto values = [&](const PatchFieldData<scalar>* e, const FvPatch& q, std::vector<scalar>& out)
                {
                    const std::size_t nf = static_cast<std::size_t>(q.size);
                    if (!e || !e->hasValue)
                        refuse("p patch '" + q.name + "' (fan) has no `value`; OpenFOAM's constructor then evaluates "
                               "the patch before `phi` exists (fanFvPatchField.C:123-126) and stops.");
                    if (!e->valueUniform && e->values.size() != nf)
                        refuse("p patch '" + q.name + "' (fan) has a `value` of " + std::to_string(e->values.size())
                               + " values on a patch of " + std::to_string(nf) + " faces.");
                    out = e->valueUniform ? std::vector<scalar>(nf, e->uniformValue) : e->values;
                };
                Case::PairFan f;
                f.patch = static_cast<label>(pi);
                f.nbrPatch = static_cast<label>(ni);
                values(d, p, f.valueOwn);
                values(dn, cs.patches[ni], f.valueNbr);
                cs.pairFans.push_back(std::move(f));
            }
            if (swirl)
            {
                const std::string w = "U patch '" + p.name + "' (swirlFanVelocity)";
                const PatchFieldData<vector>* d = findPatchEntry(Ufd, p);
                // the swirl's update runs at U.correctBoundaryConditions() (:232), at the U matrix's construction and in
                // its solve (:237-242); its jump reaches the flow through grad(U) (:221) and snGrad(U) (:251), the
                // viscous terms only, and the arm forms it on the viscous path
                if (!cs.viscous)
                    refuse(w + " in an inviscid case (mu 0): its jump reaches rhoCentralFoam's flow through grad(U) and "
                           "snGrad(U) in the viscous terms (rhoCentralFoam.C:221, :251) only; it is ported on a viscous "
                           "case.");
                if (d->swirlPName != "p")
                    refuse(w + " names `p " + d->swirlPName + "`; it is ported on rhoCentralFoam's p.");
                if (d->swirlPhiName != "phi")
                    refuse(w + " names `phi " + d->swirlPhiName + "`; rhoCentralFoam's flux is `phi`, the mass flux of "
                           "rhoCentralFoam.C:195, whose dimensions select deltaP/rho_b (swirlFanVelocityFvPatchField.C:"
                           "55-58).");
                if (d->swirlRhoName != "rho")
                    refuse(w + " names `rho " + d->swirlRhoName + "`; rhoCentralFoam's density is `rho` "
                           "(createFields.H:27-38).");
                // deltaP reads p's patch values on both sides (:45-53): a fan's carry its jump; on a plain cyclic they
                // are the two lerps of the same cells, which differ by the weights' rounding only
                if (ptypes[pi] != "fan")
                    refuse(w + ": p on the pair is `" + ptypes[pi] + "`; the swirl's deltaP (swirlFanVelocityFvPatchField."
                           "C:45-53) is ported on p a fan on the same pair.");
                Case::SwirlFan sw;
                sw.patch = static_cast<label>(pi);
                sw.nbrPatch = static_cast<label>(ni);
                cs.swirls.push_back(sw);
            }
        }
    }
    return cs;
}

void auditRhoCentralDictionaries(const Case& cs)
{
    std::fflush(stdout);
    if (cs.fvSolution) auditDict(*cs.fvSolution, "system/fvSolution");
    if (cs.turbulenceProperties) auditDict(*cs.turbulenceProperties, "constant/turbulenceProperties");
    if (cs.thermophysicalProperties) auditDict(*cs.thermophysicalProperties, "constant/thermophysicalProperties");
    // fvSchemes, at block granularity as dict_audit.cuh's auditFvSchemes does it -- whose list of blocks lacks
    // rhoCentralFoam's own top-level `fluxScheme` (readFluxScheme.H), so the list is this solver's: the blocks its
    // readers resolve, wallDist under RAS only (the model's wallDist::New)
    if (const char* e = std::getenv("BRAE_DICT_AUDIT"))
        if (std::atoi(e) == 0) return;
    FoamDict fvSchemes;
    try { fvSchemes = readDict(cs.caseDir + "/system/fvSchemes"); }
    catch (const std::exception&) { return; }
    std::vector<std::string> read = {"ddtSchemes", "gradSchemes", "divSchemes", "laplacianSchemes",
                                     "interpolationSchemes", "snGradSchemes", "fluxScheme"};
    if (cs.ras) read.push_back("wallDist");
    std::vector<std::string> unread;
    for (const auto& sub : fvSchemes.subs)
        if (std::find(read.begin(), read.end(), sub.first) == read.end()) unread.push_back(sub.first + "/ (whole block)");
    for (const auto& leaf : fvSchemes.leaves)
        if (std::find(read.begin(), read.end(), leaf.first) == read.end()) unread.push_back(leaf.first + " (entry)");
    if (unread.empty()) return;
    std::fprintf(stderr, "brae NOTICE [unread] system/fvSchemes -- %zu entr%s brae never looked at:\n", unread.size(),
                 unread.size() == 1 ? "y" : "ies");
    for (const std::string& k : unread) std::fprintf(stderr, "brae NOTICE [unread]   %s\n", k.c_str());
    std::fprintf(stderr, "brae NOTICE [unread]   (fvSchemes is audited by block: its entries are text-parsed and not "
                         "tracked one by one)\n");
}

} // namespace rhoCentral
} // namespace brae
