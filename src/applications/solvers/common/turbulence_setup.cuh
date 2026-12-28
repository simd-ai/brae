#pragma once
// Shared turbulence model + start-field setup for the steady (gpuSimpleFoam) and transient (gpuPimpleFoam) drivers.
// readTurbulenceModel: constant/turbulenceProperties RASModel -> ctl.turbulent/sst/sa/lm + coeffs. readTurbulenceFields:
// reads k/second/nut (or nuTilda/nut for SA, +ReThetat/gammaInt for LM), the nut wall function from the 0/nut BC,
// guards wall-function-on-non-wall patches, and applies the turbulent-inlet BCs. Bodies extracted verbatim from
// gpuSimpleFoam so both drivers stay identical. Call readTurbulenceModel BEFORE readTurbulenceFields (needs ctl.sst).
#include "solver_controls.cuh"
#include "patch_entry_lookup.cuh"
#include "foam_dict.cuh"
#include "brae_notice.cuh"
#include "foam_field_reader.cuh"
#include "geometric_field.cuh"
#include "fv_patch.cuh"
#include "kepsilon_coeffs.cuh"
#include "komega_sst_coeffs.cuh"
#include "spalart_coeffs.cuh"
#include "turbulent_inlet.cuh"
#include "frozen_bc_guard.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>   // std::strtod: readUPlusTable's data
#include <fstream>   // readUPlusTable: a missing table stops the run
#include <string>
#include <utility>
#include <vector>

namespace brae {

// constant/turbulenceProperties RASModel -> ctl turbulence flags + coeffs (ctl.turbulent must already be set).
// The nut wall function the case's 0/nut SELECTS, and the refusals that go with it. Free rather than a
// lambda inside readTurbulenceFields because simpleFoamV2 needs the same answer: it had no selector at
// all and ran the k-based nutk under every BC, so a `nutUBlendedWallFunction` case got a wall viscosity
// from the wrong formula -- measured on backwardFacingStep2D as a wall nut of 0 where the dispatching
// path gives up to 1.5e-01. One implementation, because a second one is how the two paths disagree
// about what the case asked for.
// Foam::bound's lower bounds, read from the TOP LEVEL of a RAS or LES sub-dict exactly as OpenFOAM
// does: RASModel.C:73-99 and LESModel.C:82-111 both call getOrAddToDict("kMin"/"epsilonMin"/"omegaMin",
// <the sub-dict>, ..., SMALL). A free function with three callers rather than three parses, because
// brae has THREE independent readers of constant/turbulenceProperties -- this one, simpleFoamV2's own,
// and the rhoSimpleFoam mirror's -- and a key added to one of them is a key silently ignored on the
// other two. That is the shape the turbulence preconditioner policy was in until it was made one rule.
//
// `dict` is the RAS or the LES sub-dict; null leaves every default alone. nuTilda, ReThetat and gammaInt
// are NOT plumbed: OpenFOAM bounds those at a literal Zero (SpalartAllmarasBase.C:487, kOmegaSSTLM.C:548
// and :585), not at kMin, so brae's 0.0 there is already right.
// The model's KEYWORD, as OpenFOAM reads it: getCompat<word>("model", {{"RASModel", -2006}}) and its
// sibling for LES (RASModel.C:140-144, LESModel.C:158-162) -- `model`, and the older name only where that
// is absent. brae's three turbulenceProperties readers took the older name alone, so a case written
// `RAS { model SpalartAllmaras; }` (the boxy5 UAV case, staged from OpenFOAM-13's momentumTransport) was
// refused as an empty RASModel. interFoam's reader (inter_turbulence_cpp.cu) already read it this way.
//   BRAE_CONTROL_TURB_MODEL_COMPAT_ONLY=1: a gate's CONTROL, deliberately wrong -- the older name alone,
//   the same switch interFoam's reader honours.
inline std::string turbulenceModelWord(
    const FoamDict* sub,
    const char*     older)
{
    if (!sub)
    {
        return std::string();
    }
    static const bool compatOnly = std::getenv("BRAE_CONTROL_TURB_MODEL_COMPAT_ONLY") != nullptr;
    if (!compatOnly && sub->found("model"))
    {
        return sub->wordOr("model", "");
    }
    return sub->wordOr(older, "");
}

inline void readTurbulenceMinima(
    const FoamDict* dict,
    scalar&         kMin,
    scalar&         epsilonMin,
    scalar&         omegaMin)
{
    if (!dict) return;
    kMin       = dict->scalarOr("kMin", kMin);
    epsilonMin = dict->scalarOr("epsilonMin", epsilonMin);
    omegaMin   = dict->scalarOr("omegaMin", omegaMin);
}

inline bool isNutWallFnType(const std::string& t)
{
    return t == "nutkWallFunction"      || t == "nutUSpaldingWallFunction"
        || t == "nutLowReWallFunction"  || t == "nutUBlendedWallFunction"
        || t == "nutUWallFunction"      || t == "atmNutkWallFunction"
        || t == "nutkRoughWallFunction" || t == "nutURoughWallFunction"
        || t == "atmNutWallFunction"    || t == "atmNutUWallFunction"
        || t == "nutTabulatedWallFunction";
}

inline void selectNutWall(
    const FieldData<scalar>&    nutFD,
    const std::vector<FvPatch>& fvp,
    bool                        sa,
    const std::string&          modelName,
    NutWall&                    nutWall,
    AtmNutkWall&                atmNutk,
    NutWallLawCase*             nutLaw = nullptr,
    std::string*                uPlusTableName = nullptr,
    // nutkWallFunction / nutUWallFunction's blender on the walls, for a driver whose wall nut blends (its kernels take one
    // for every wall); null for one that does not, whose factory refuses a blender other than the default
    WallBlender*                nutBlend = nullptr)
{

            std::string wallFnSeen;   // the first wall function seen; a second, different one refuses
            bool blendSeen = false;   // nutBlend holds a wall's blender; a second wall with another refuses
            for (const auto& pb : nutFD.boundary)
            {
                // Only wall patches drive the choice -- resolved through the same machinery buildField
                // uses, so a regex key covering the walls counts as the walls. An entry resolving to NO
                // patch keeps participating (the old exact-name compare let it, and the refusal
                // fixtures stage conflicts through exactly such entries).
                const auto resolved = patchesResolvingTo(nutFD.boundary, pb, fvp);
                bool onWall = resolved.empty();
                for (const FvPatch* q : resolved)
                    if (q->type == "wall") { onWall = true; break; }
                if (!onWall) continue;
                // nutkRoughWallFunction: its calcNut limits against the PREVIOUS wall nut
                // (nutkRoughWallFunctionFvPatchScalarField.C:101-114). DeviceSimpleSolver carries that history
                // (applyNutkRoughWall) and its drivers say so with a WallFunctionScope; any other driver here would
                // recompute the wall nut from k alone, so it is refused by name rather than run as nutk -- which it
                // silently was, once the factory stopped refusing the type. SpalartAllmaras runs Spalding's law.
                if (pb.type == "nutkRoughWallFunction")
                {
                    if (!(wallFunctionCarried() & carriesNutkRough) || sa)
                    {
                        throw std::runtime_error(
                            "brae: nut patch '" + pb.name + "' is nutkRoughWallFunction, which the " + modelName
                            + " closure of this driver does not carry. Refusing rather than run it as "
                            "nutkWallFunction.");
                    }
                    nutWall = NutWall::NutkRough;
                }
                // nutURoughWallFunction, atmNutWallFunction, atmNutUWallFunction: velocity laws of the patch's own entries
                // (nutWallLawValue), carried by a driver that hands nutLaw in. One law serves every wall here, so a second
                // patch of the same type with other entries is refused below, as a second type is. SpalartAllmaras would
                // run Spalding's law over every wall in its branch of the driver, so it is refused here by name.
                // nutTabulatedWallFunction reads u+ from a uniformInterpolationTable in constant/
                // (nutUTabulatedWallFunctionFvPatchScalarField.C:140-162): carried by a driver that hands uPlusTableName
                // in and reads the table (readUPlusTable). One table serves every wall here, so a second patch naming
                // another is refused, as a second type is. SpalartAllmaras would run Spalding's law over every wall.
                if (pb.type == "nutTabulatedWallFunction")
                {
                    if (!uPlusTableName || sa)
                    {
                        throw std::runtime_error(
                            "brae: nut patch '" + pb.name + "' is nutTabulatedWallFunction, which the " + modelName
                            + " closure of this driver does not carry. Refusing rather than run another wall law.");
                    }
                    if (wallFnSeen == pb.type && *uPlusTableName != pb.uPlusTable)
                    {
                        throw std::runtime_error(
                            "brae: 0/nut carries nutTabulatedWallFunction on more than one wall patch with different "
                            "tables ('" + *uPlusTableName + "' and '" + pb.uPlusTable + "' on '" + pb.name + "'). This "
                            "driver applies ONE table to every wall; OpenFOAM honours each patch's own. Refusing rather "
                            "than run one patch's table on another.");
                    }
                    *uPlusTableName = pb.uPlusTable;
                    nutWall = NutWall::Tabulated;
                }
                // nutkWallFunction / nutUWallFunction's blender (wallFunctionBlenders, resolved and checked as the factory
                // resolves it): the kernels take one for every wall, so walls naming different blenders are refused, as two
                // wall functions are
                if (nutBlend && (pb.type == "nutkWallFunction" || pb.type == "nutUWallFunction"))
                {
                    const WallBlender b = resolveWallBlender(pb);
                    const bool binomial = b.kind == static_cast<int>(WallBlend::Binomial);
                    if (blendSeen && (b.kind != nutBlend->kind || (binomial && b.n != nutBlend->n)))
                    {
                        throw std::runtime_error(
                            "brae: 0/nut carries " + pb.type + " on more than one wall patch with different blenders ('"
                            + pb.name + "' runs " + wallBlendName(b.kind) + ", another wall "
                            + wallBlendName(nutBlend->kind) + "). This driver applies ONE blender to every wall; OpenFOAM "
                            "honours each patch's own. Refusing rather than run one patch's blender on another.");
                    }
                    *nutBlend = b;
                    blendSeen = true;
                }
                const bool lawType = pb.type == "nutURoughWallFunction" || pb.type == "atmNutWallFunction"
                                  || pb.type == "atmNutUWallFunction";
                if (lawType)
                {
                    if (!nutLaw || sa)
                    {
                        throw std::runtime_error(
                            "brae: nut patch '" + pb.name + "' is " + pb.type + ", which the " + modelName
                            + " closure of this driver does not carry. Refusing rather than run another wall law.");
                    }
                    NutWallLawCase law;
                    WallFunctionCoeffs co;
                    co.Cmu = pb.wfCmu;
                    co.kappa = pb.wfKappa;
                    co.E = pb.wfE;
                    law.Cmu25 = std::sqrt(std::sqrt(co.Cmu));
                    law.kappa = co.kappa;
                    law.E = co.E;
                    law.yPlusLam = co.yPlusLam();
                    // none of the three laws built here blends: nutURoughWallFunction has no blender
                    // (nutURoughWallFunctionFvPatchScalarField.H:99, from nutWallFunction), and atmNut and atmNutU
                    // read one in their base constructors but override calcNut (atmNutWallFunctionFvPatchScalarField.H:147,
                    // atmNutUWallFunctionFvPatchScalarField.H:110), so their nut never sees it
                    law.wallBlend = -1;
                    law.wallBlendN = 4;
                    if (pb.type == "nutURoughWallFunction")
                    {
                        // MUST_READ entries (nutURoughWallFunctionFvPatchScalarField.C:277-281); the factory refuses a
                        // missing one by name when the field is built
                        law.kind = static_cast<int>(NutWall::NutURough);
                        law.roughnessHeight = pb.roughnessHeight;
                        law.roughnessConstant = pb.roughnessConstant;
                        law.roughnessFactor = pb.roughnessFactor;
                        law.maxIter = static_cast<int>(pb.nutMaxIter);
                        law.tolerance = pb.hasNutTolerance ? pb.nutTolerance : scalar(1.0e-4);
                        nutWall = NutWall::NutURough;
                    }
                    else
                    {
                        // z0 (MUST_READ), z0Min (atmNut, default SMALL) and boundNut (atmNutU, default true):
                        // atmNutWallFunctionFvPatchScalarField.C:165-174, atmNutUWallFunctionFvPatchScalarField.C:152-153
                        const bool atmNut = (pb.type == "atmNutWallFunction");
                        law.kind = atmNut ? static_cast<int>(NutWall::AtmNut) : static_cast<int>(NutWall::AtmNutU);
                        law.z0 = pb.ablZ0;
                        law.z0Min = pb.hasZ0Min ? pb.z0Min : scalar(1.0e-15);
                        law.boundNut = atmNut ? ((pb.hasAtmBoundNut ? pb.atmBoundNut : true) ? 1 : 0)
                                              : (atmNutUBoundNut(pb.hasAtmBoundNut, pb.atmBoundNut, pb.name) ? 1 : 0);
                        nutWall = atmNut ? NutWall::AtmNut : NutWall::AtmNutU;
                    }
                    // a second wall with its own entries runs its own: DeviceSimpleSolver hands every boundary face its
                    // patch's law (nutLawFace_, nutWallLawCaseOf), where this refused any difference between two walls.
                    // nutLaw keeps the last wall's, for BRAE_CONTROL_WALL_COEFFS_MODEL=1 (one law on every wall)
                    *nutLaw = law;
                    printf("  nut wall function: %s (velocity-based, honoured on %s per the BC)\n",
                           pb.type.c_str(),
                           modelName.c_str());
                }
                else if (pb.type == "nutUSpaldingWallFunction") { nutWall = NutWall::Spalding; }
                // nutUBlendedWallFunction's exponent is the patch's `n`, 4 by default (nutUBlendedWallFunctionFvPatchScalarField.C:
                // 173): DeviceSimpleSolver hands each face its patch's own (NutWallFaceCoeffs::blendedN), where this refused
                // any n but 4. The refusal stays for a driver that does not carry the per-face list (nutLaw null: the
                // drivers that hand none in run 4 on every face)
                else if (pb.type == "nutUBlendedWallFunction")
                {
                    if (!nutLaw && pb.hasWfBlendN && pb.wfBlendN != scalar(4))
                    {
                        throw std::runtime_error(
                            "brae: nut patch '" + pb.name + "' is nutUBlendedWallFunction with n " + std::to_string(pb.wfBlendN)
                            + "; this driver's blended law takes OpenFOAM's default n 4 only. Refusing rather than run 4.");
                    }
                    nutWall = NutWall::Blended;
                }
                // nutUWallFunction: OF's default blender is STEPWISE (nutUWallFunctionFvPatchScalarField.C:259,
                // wallFunctionBlenders(dict, blenderType::STEPWISE, 4)). Any other blender is a different
                // formula, so it is refused rather than approximated by the stepwise one.
                else if (pb.type == "nutUWallFunction") { nutWall = NutWall::NutU; }
                else if (pb.type == "atmNutkWallFunction")   // atmospheric rough-wall nut (k-based path + roughness z0)
                {
                    // the law by the patch type, a z0 of 0 included (AtmNutkWall): OpenFOAM's calcNut takes the patch's z0
                    // whatever it is (atmNutkWallFunctionFvPatchScalarField.C:44-107), and a case's z0 1e-300 reads as 0
                    // (TokenStream::nextScalar). CONTROL BRAE_CONTROL_ATM_SELECT_BY_Z0=1: only where z0 > 0, nutkWallFunction's
                    // smooth law elsewhere, as before (the bc_rows nut_walls_unbounded arm, simpleFoam p 1.299e+03 off
                    // OpenFOAM's, Arrhenius 6715595; 7.7e-10 by the type, 6715584)
                    static const bool atmByZ0 = std::getenv("BRAE_CONTROL_ATM_SELECT_BY_Z0") != nullptr;
                    atmNutk.on = !atmByZ0 || pb.ablZ0 > scalar(0);
                    atmNutk.z0 = pb.ablZ0;               // roughness length (from `z0` / $z0 include)
                    atmNutk.boundNut = pb.atmBoundNut;   // clamp nut>=0 option
                    printf("  nut wall function: atmNutkWallFunction (rough, z0=%g, boundNut=%s) on %s per the BC\n",
                           (double)atmNutk.z0, atmNutk.boundNut ? "true" : "false", modelName.c_str());
                }
                // nutLowReWallFunction: OF's calcNut() returns Zero UNCONDITIONALLY
                // (nutLowReWallFunctionFvPatchScalarField.C:38-42 is the entire function). This used to
                // warn on stderr and fall through to nutk, justified as identical on a resolved mesh --
                // and that justification does not hold: nutk's yPlus is the K-BASED
                // Cmu^0.25*y*sqrt(k)/nu, not u_tau*y/nu, so a mesh resolved in friction units can carry
                // k-based y+ above yPlusLam and take the log branch where OpenFOAM returns 0. It is now
                // selected rather than substituted; writing zero is exact and cheaper than the log law.
                else if (pb.type == "nutLowReWallFunction") { nutWall = NutWall::LowRe; }
                // ONE SELECTOR, SO ONE FUNCTION. OpenFOAM dispatches per patch --
                // nutWallFunctionFvPatchScalarField.C:181-184 is operator==(calcNut()) on each patch's own
                // object -- so every wall may carry a different one and OpenFOAM honours each. nutWall
                // is a single case-wide value, and the winner's kernel then rewrites EVERY wall face
                // (device_kepsilon.cu spaldingNutKernel/blendedNutKernel/nutUWallKernel all write
                // unconditionally where isWall). The per-face rescues are gated `type != wall`, so nothing
                // spares the losing patch.
                //
                // Two ways that went wrong silently, both now refused rather than resolved by accident:
                //   * LAST WINS. The loop assigns as it walks the boundary list, so the last matching
                //     patch decided for all of them.
                //   * nutk CANNOT WIN BACK. There is no `nutkWallFunction` branch here and no restoring
                //     else, so once any patch selected a non-nutk function every wall got it -- including
                //     the walls that explicitly asked for nutkWallFunction.
                //
                // Same shape as the z0 refusal this driver already carries for atmNutkWallFunction
                // (simpleFoamV2.cu:942-952): brae holds one value, so two different ones must be refused
                // rather than averaged into a case nobody described.
                if (!wallFnSeen.empty() && wallFnSeen != pb.type && isNutWallFnType(pb.type))
                    throw std::runtime_error(
                        "brae: 0/nut carries more than one nut wall function on wall patches ('"
                        + wallFnSeen + "' and '" + pb.type + "'). This driver applies ONE wall function to "
                        "every wall, so running would give a wall the function another patch asked for. "
                        "OpenFOAM dispatches per patch and honours both. Refusing rather than silently "
                        "picking whichever the boundary list happens to end on.");
                if (isNutWallFnType(pb.type)) wallFnSeen = pb.type;
            }
            const bool lawSelected = nutWall == NutWall::NutURough || nutWall == NutWall::AtmNut
                                  || nutWall == NutWall::AtmNutU;
            if (nutWall == NutWall::NutkRough)
            {
                printf("  nut wall function: nutkRoughWallFunction (k-based, Ks and Cs per face, limited against the "
                       "previous wall nut, honoured on %s per the BC)\n",
                       modelName.c_str());
            }
            else if (nutWall == NutWall::Tabulated)
            {
                printf("  nut wall function: nutTabulatedWallFunction (u+ from constant/%s, honoured on %s per the BC)\n",
                       uPlusTableName->c_str(),
                       modelName.c_str());
            }
            else if (!sa && nutWall != NutWall::Nutk && !lawSelected)
            {
                // LowRe is NOT velocity-based, so it cannot ride the ternary below -- labelling it
                // `nutUBlendedWallFunction (velocity-based)` would misreport the one case this branch
                // was just taught to handle.
                if (nutWall == NutWall::LowRe)
                    printf("  nut wall function: nutLowReWallFunction (nut = 0 at the wall, honoured on "
                           "%s per the BC)\n", modelName.c_str());
                else
                    printf("  nut wall function: %s (velocity-based, honoured on %s per the BC)\n",
                           nutWall == NutWall::Spalding ? "nutUSpaldingWallFunction"
                           : nutWall == NutWall::NutU ? "nutUWallFunction" : "nutUBlendedWallFunction",
                           modelName.c_str());
            }
}

// What the CALLING DRIVER can actually RUN. OpenFOAM's laminarModel::New selects from a table of
// three -- Stokes, generalizedNewtonian and Maxwell (turbulentFluidThermoModels.C compressible,
// turbulentTransportModels.C incompressible) -- but which of them a given brae driver APPLIES is a
// property of the driver, not of OpenFOAM, and this reader is shared by six of them.
//
// There is NO DEFAULT, deliberately: a permissive default is exactly how a shared reader comes to
// promise a capability on behalf of a driver that has none. That already happened here. `ctl.gnPowerLaw`
// is consumed ONLY on the compressible legacy path (device_simple_foam.cu:1319, guarded by
// `compressible_`, and :3540 inside rhoSimpleStep), so incompressible simpleFoam read the model,
// PRINTED "laminar generalizedNewtonian/powerLaw: n=..." and then ran Stokes -- a case told, in its own
// log, that a viscosity model it never got was in force. Omitting the default makes the compiler list
// every call site so each one states the truth about itself.
struct LaminarEnvelope
{
    const char* driver;                    // named in the refusal, so the message says WHICH arm
    bool        generalizedNewtonianPowerLaw;
    bool        maxwell;
};


// OF laminarModel::New. `simulationType laminar` DOES NOT MEAN "no model": Stokes is one entry in that
// table and the only one that leaves the molecular viscosity alone.
inline void readLaminarModel(
    const FoamDict&        turbProps,
    DeviceSimpleControls&  ctl,
    const LaminarEnvelope& env)
{
        // `simulationType laminar` DOES NOT MEAN "no model". OF selects a laminarModel, and the default
        // (Stokes) is the only one that leaves the molecular viscosity alone. A
        //     laminar { model generalizedNewtonian; viscosityModel powerLaw; ... }
        // replaces nu with a strain-rate-dependent field, which is a different momentum equation.
        //
        // REFUSED RATHER THAN IGNORED. Measured on squareBendLiqNoNewtonian: OF's powerLaw is
        //     nu = max(nuMin, min(nuMax, nu0*pow(max(strainRate, SMALL), n-1)))
        // and with that case's nu0 = mu/rho ~ 8.9e-7, n = 0.4 and nuMin = 1e-3, nu sits AT nuMin over
        // essentially the whole field -- about 1120x the Newtonian value. brae previously read
        // `simulationType laminar`, never looked inside the sub-dictionary, ran with the molecular nu and
        // produced a confident non-converged answer (Ux 1.9e-2, p 3.4e-1 still oscillating at iteration
        // 500). The dict audit did flag `laminar/` as unread, which is what a notice is for; a viscosity
        // model is not a notice-level omission.
        {
            if (const FoamDict* lam = turbProps.subDict("laminar"))
            {
                // laminarModel.C reads `model`, with the pre-v2006 spelling `laminarModel` as an alias.
                // A case using the old key got Stokes silently.
                const std::string lmodel = lam->found("model") ? lam->wordOr("model", "Stokes")
                                                               : lam->wordOr("laminarModel", "Stokes");
                if (lmodel == "generalizedNewtonian")
                {
                    // THE ENVELOPE, before anything is parsed: a driver that does not apply the model
                    // must refuse the case, not read the coefficients and announce them. nuEff() RETURNS
                    // nu_ (generalizedNewtonian.C:139-146) -- the model REPLACES the molecular viscosity
                    // rather than adding to it -- so ignoring it is a different momentum equation, not a
                    // small error. Measured on OpenFOAM's own squareBendLiqNoNewtonian: nu sits at nuMin
                    // = 1e-3 over the whole field against a molecular mu/rho of 3.9e-7..9.1e-7, which is
                    // 1101x to 2532x. Measured on validation/rhoBox with that same laminar block: brae
                    // ignoring it differs from OpenFOAM by 5.74e-01 relative on U.
                    if (!env.generalizedNewtonianPowerLaw)
                        throw std::runtime_error(
                            std::string("brae: ") + env.driver + " -- constant/turbulenceProperties asks "
                            "for `laminar { model generalizedNewtonian; }`, which this arm does not apply. "
                            "OpenFOAM's generalizedNewtonian nuEff() RETURNS the model's nu rather than "
                            "adding to the molecular one, so running without it is a different momentum "
                            "equation: on OpenFOAM's own squareBendLiqNoNewtonian the model's nu is 1101x "
                            "to 2532x the molecular value. Refusing rather than running Stokes under "
                            "another model's name.");
                    // TWO optionalSubDict levels, as OpenFOAM resolves them. The model's coeffDict_ is
                    // laminar.optionalSubDict("generalizedNewtonianCoeffs") (laminarModel.C:73), and
                    // generalizedNewtonianViscosityModel::New reads `viscosityModel` from THAT, mandatory
                    // (generalizedNewtonianViscosityModelNew.C:39); powerLaw then reads its coefficients
                    // from coeffDict_.optionalSubDict("powerLawCoeffs") (powerLaw.C:62). The tutorial writes
                    // everything flat in laminar{}; a case nesting it one level down used to be refused
                    // as "viscosityModel ''" because only the flat spelling was looked at.
                    const FoamDict* gc = lam->subDict("generalizedNewtonianCoeffs");
                    const FoamDict& cd = gc ? *gc : *lam;
                    if (!cd.found("viscosityModel"))
                        throw std::runtime_error(
                            "brae: laminar model generalizedNewtonian needs `viscosityModel` (OpenFOAM reads "
                            "it with no default, generalizedNewtonianViscosityModelNew.C:39).");
                    const std::string vm = cd.wordOr("viscosityModel", "");
                    if (vm != "powerLaw")
                        throw std::runtime_error(
                            "brae: unsupported generalizedNewtonian viscosityModel '" + vm +
                            "' (only 'powerLaw' is implemented; OpenFOAM v2412 also offers BirdCarreau, "
                            "Casson, CrossPowerLaw, HerschelBulkley and strainRateFunction).");
                    const FoamDict* co = cd.subDict("powerLawCoeffs");
                    const FoamDict& src = co ? *co : cd;
                    ctl.gnPowerLaw = true;
                    // ALL THREE are required: OF powerLaw.C:63-65 constructs n_, nuMin_ and nuMax_
                    // straight from the dict with no default, and fatals on a missing entry. The old
                    // guard tested only nuMax, so a case missing `n` silently got n = 1.0 -- which makes
                    // nu = nu0 identically, the NEWTONIAN answer, on a case that asked for shear
                    // thinning. squareBendLiqNoNewtonian records what that is worth: nu sits at nuMin
                    // over essentially the whole field, ~1120x the Newtonian value (see above).
                    if (!src.found("n") || !src.found("nuMin") || !src.found("nuMax"))
                        throw std::runtime_error(
                            "brae: generalizedNewtonian powerLaw needs all three of n, nuMin, nuMax "
                            "(OpenFOAM powerLaw.C constructs each with no default and fatals without "
                            "it); missing: " + std::string(!src.found("n") ? "n " : "")
                            + (!src.found("nuMin") ? "nuMin " : "")
                            + (!src.found("nuMax") ? "nuMax" : ""));
                    ctl.gnN     = src.scalarOr("n", 1.0);
                    ctl.gnNuMin = src.scalarOr("nuMin", 0.0);
                    ctl.gnNuMax = src.scalarOr("nuMax", 0.0);
                    if (ctl.gnNuMax <= 0.0)
                        throw std::runtime_error("brae: generalizedNewtonian powerLaw needs nuMin and nuMax.");
                    std::printf("  laminar generalizedNewtonian/powerLaw: n=%.4g nuMin=%.4g nuMax=%.4g"
                                "  (nu = clamp(nu0*strainRate^(n-1)))\n", ctl.gnN, ctl.gnNuMin, ctl.gnNuMax);
                }
                else if (lmodel == "Maxwell")
                {
                    if (!env.maxwell)
                        throw std::runtime_error(
                            std::string("brae: ") + env.driver + " -- constant/turbulenceProperties asks "
                            "for `laminar { model Maxwell; }`, a viscoelastic stress transport this arm "
                            "does not run. Refusing rather than solving the Newtonian momentum equation "
                            "under a viscoelastic model's name.");
                    // OF laminarModels::Maxwell. dimensionedScalar(name, dims, coeffDict_) THROWS when the
                    // entry is absent, and coeffDict_ is dictionary::optionalSubDict("MaxwellCoeffs") --
                    // so both spellings the tutorials use are valid: planarPoiseuille writes the
                    // sub-dictionary, planarContraction writes the keys inline.
                    const FoamDict* mc = lam->subDict("MaxwellCoeffs");
                    const FoamDict& src = mc ? *mc : *lam;
                    ctl.maxwell = true;
                    ctl.maxwellNuM    = src.scalarOr("nuM", -1.0);
                    ctl.maxwellLambda = src.scalarOr("lambda", -1.0);
                    if (!(ctl.maxwellNuM >= 0.0) || !(ctl.maxwellLambda > 0.0))
                        throw std::runtime_error(
                            "brae: laminar model Maxwell needs `nuM` (>= 0) and `lambda` (> 0), in "
                            "MaxwellCoeffs{} or directly in laminar{}. OpenFOAM also refuses without them "
                            "-- there is no default relaxation time.");
                    std::printf("  laminar Maxwell (viscoelastic): nuM=%.4g lambda=%.4g"
                                "  (nu0 = nu + nuM; stress relaxes over lambda)\n",
                                ctl.maxwellNuM, ctl.maxwellLambda);
                }
                else if (lmodel != "Stokes")
                    throw std::runtime_error(
                        "brae: unsupported laminar model '" + lmodel + "' in constant/turbulenceProperties. "
                        "brae has 'Stokes' (the OF default, molecular viscosity unchanged), "
                        "'generalizedNewtonian' and 'Maxwell'. A "
                        "generalizedNewtonian model replaces nu with a strain-rate-dependent field, so "
                        "running without it is a different momentum equation, not an approximation.");
            }
        }
}


// RAS/LES selection, plus the laminar table above when the case is not turbulent. The envelope is
// carried through rather than defaulted -- see LaminarEnvelope.
// `RAS { kEpsilonCoeffs { ... } }` -- OpenFOAM's own names and its own defaults, read into the one
// coefficients struct the closures take. Shared because a second solver reading the same block its own
// way is how a coefficient ends up honoured on one path and defaulted on another: simpleFoamV2 read
// `realizableKECoeffs` and never read this one at all, so a case naming `Cmu 0.12` ran 0.09 under its
// own name. Returns the dict (or null) so a caller can say whether it came from the case.
//
// THE k-epsilon FAMILY'S DICTIONARY, as RASModel.C:72 finds it: coeffDict_ = RAS.optionalSubDict(type() + "Coeffs"), the
// sub-dictionary when there is one, else RAS{} itself. brae took the sub-dictionary only, so coefficients written flat in
// RAS{} ran at the defaults. CONTROL BRAE_CONTROL_RAS_COEFFS_SUBDICT_ONLY=1: the sub-dictionary or nothing, as before --
// deliberately wrong. See tests/bc_rows/rows_wfcoeff.py
inline const FoamDict* rasCoeffDict(const FoamDict* ras, const std::string& model)
{
    if (!ras)
    {
        return nullptr;
    }
    static const bool subDictOnly = std::getenv("BRAE_CONTROL_RAS_COEFFS_SUBDICT_ONLY") != nullptr;
    if (subDictOnly)
    {
        static bool said = false;
        if (!said)
        {
            said = true;
            std::printf("  *** CONTROL MODE: the k-epsilon models read their coefficients from <model>Coeffs only, not "
                        "from RAS{} without one. This run is deliberately wrong. ***\n");
        }
        return ras->subDict(model + "Coeffs");
    }
    return ras->optionalSubDict(model + "Coeffs");
}

// kappa and E are not the model's: kEpsilon reads Cmu C1 C2 C3 sigmak sigmaEps alone (kEpsilon.C:104-155), and its wall
// functions take their own patch's kappa and E (wallFunctionCoefficients.C:73-78). brae read both here and ran them at every
// wall; a kappa or an E in this dictionary is dead text in OpenFOAM. CONTROL BRAE_CONTROL_WALL_COEFFS_MODEL=1: read and run
// at the walls, as before -- deliberately wrong
inline void readWallKappaEFromModel(const FoamDict* d, scalar& kappa, scalar& E)
{
    static const bool modelWide = std::getenv("BRAE_CONTROL_WALL_COEFFS_MODEL") != nullptr;
    if (modelWide && d)
    {
        kappa = d->scalarOr("kappa", kappa);
        E = d->scalarOr("E", E);
    }
}

inline const FoamDict* readKEpsilonCoeffsDict(const FoamDict* ras, KEpsilonCoeffs& c)
{
    const FoamDict* kec = rasCoeffDict(ras, "kEpsilon");
    if (!kec) return nullptr;
    c.Cmu      = kec->scalarOr("Cmu",      c.Cmu);
    c.C1       = kec->scalarOr("C1",       c.C1);
    c.C2       = kec->scalarOr("C2",       c.C2);
    c.C3       = kec->scalarOr("C3",       c.C3);
    c.sigmaK   = kec->scalarOr("sigmak",   c.sigmaK);
    c.sigmaEps = kec->scalarOr("sigmaEps", c.sigmaEps);
    readWallKappaEFromModel(kec, c.kappa, c.E);
    return kec;
}

// The RAS and LES models readTurbulenceModel takes (and the LES deltas): the reader refuses any other name against these lists,
// and `brae capabilities` prints them. Which solver takes which simulationType is each driver's own (simpleFoam: RAS or laminar;
// pimpleFoam: RAS, LES or laminar; rhoSimpleFoam's mirror: kEpsilon or kOmegaSST; interFoam: its own reader).
inline const std::vector<std::string>& rasModelNames()
{
    static const std::vector<std::string> n = {"kEpsilon", "RNGkEpsilon", "realizableKE", "kOmegaSST", "kOmegaSSTLM",
                                               "SpalartAllmaras"};
    return n;
}

inline const std::vector<std::string>& lesModelNames()
{
    static const std::vector<std::string> n = {"Smagorinsky", "WALE", "SpalartAllmarasDES", "SpalartAllmarasDDES",
                                               "SpalartAllmarasIDDES", "kOmegaSSTDES", "kOmegaSSTDDES", "kOmegaSSTIDDES"};
    return n;
}

inline const std::vector<std::string>& lesDeltaNames()
{
    static const std::vector<std::string> n = {"cubeRootVol", "maxDeltaxyz", "IDDESDelta"};
    return n;
}

inline bool listHas(const std::vector<std::string>& list, const std::string& w)
{
    return std::find(list.begin(), list.end(), w) != list.end();
}

// The two kOmegaSSTBase switches DeviceSimpleSolver's SST closure (device_komega_sst.cu) does not carry, refused by
// name from the dictionary readKOmegaSSTCoeffs read. F3 multiplies F23 by F3 = 1 - tanh((min(150 nu/(omega y^2), 10))^4)
// (kOmegaSSTBase.C:89-113), which reaches nut (:123) and GbyNu0 (:561-567); decayControl adds beta*sqr(omegaInf) to the
// omega equation and betaStar*omegaInf*kInf to k's (:449-468, :584, :609). The closure takes F23 = F2 and neither
// source, and readKOmegaSSTCoeffs consumed F3, so `F3 true` was not even reported unread. MEASURED on simpleFoam
// pitzDaily with kOmegaSST, 50 iterations: OpenFOAM moves U by 1.9e-02 with F3 true and 8.4e-03 with decayControl
// (kInf 0.1, omegaInf 100), while brae's fields were byte-identical to the run without either. interFoam
// (inter_turbulence_cpp.cu) and rhoCentralFoam (compressibleRAS_cpp.cu) refuse them in their own readers; rhoSimpleFoam's
// mirror calls this one (rhoCreateFields_cpp.cu).
inline void refuseUncarriedSSTSwitches(
    const FoamDict* parent,
    const std::string& coeffsName,
    const std::string& model)
{
    const FoamDict* kc = parent ? parent->optionalSubDict(coeffsName) : nullptr;
    if (!kc) return;
    // with no such sub-dictionary OpenFOAM reads the switches from the model's dictionary itself (RASModel.C:72)
    const std::string where = parent->subDict(coeffsName) ? coeffsName : "the model's dictionary (no " + coeffsName + ")";
    if (kc->literalSwitchOr("F3", false))
    {
        throw std::runtime_error("brae: " + model + ": " + where + " sets `F3 " + kc->wordOr("F3", "true")
                                 + "`. OpenFOAM then multiplies F23 by F3 (kOmegaSSTBase.C:103-113), which reaches nut "
                                 "and the production limiter; this driver's closure takes F23 = F2. Not ported; "
                                 "refused rather than run without it.");
    }
    // omegaInf 0, its default, zeroes both sources (kOmegaSSTBase.C:584, :609), so the closure is OpenFOAM's there
    if (sstDecayUncarried(*kc))
    {
        throw std::runtime_error("brae: " + model + ": " + where + " sets `decayControl "
                                 + kc->wordOr("decayControl", "true") + "`. OpenFOAM then adds beta*sqr(omegaInf) to "
                                 "the omega equation and betaStar*omegaInf*kInf to k's (kOmegaSSTBase.C:584, :609); "
                                 "this driver's closure carries neither term. Not ported; refused rather than run "
                                 "without them.");
    }
    // read (and zeroed) by OpenFOAM when decayControl is off (kOmegaSSTBase.C:463-467): consulted, not unread
    kc->find("kInf");
    kc->find("omegaInf");
}

// IDDESDelta's own entries (IDDESDelta.C:135-175). Read from the LES dictionary's IDDESDeltaCoeffs, or from the LES dictionary
// itself when there is none (optionalSubDict) -- not from the model's coefficients, which neither SpalartAllmarasIDDES nor
// kOmegaSSTIDDES reads Cw from. Returns Cw (default 0.15) and sets the hmax choice; any hmax but maxDeltaxyz and
// maxDeltaxyzCubeRoot is refused by name. CONTROL BRAE_CONTROL_IDDES_CW_MODEL_DICT=1: Cw from the model's coefficients.
inline scalar readIddesDelta(
    const FoamDict& les,
    const FoamDict* modelCoeffs,
    scalar CwDefault,
    DeviceSimpleControls& ctl)
{
    const FoamDict* sub = les.subDict("IDDESDeltaCoeffs");
    const FoamDict& ic = sub ? *sub : les;
    scalar Cw = ic.scalarOr("Cw", CwDefault);
    if (std::getenv("BRAE_CONTROL_IDDES_CW_MODEL_DICT") != nullptr)
    {
        Cw = modelCoeffs ? modelCoeffs->scalarOr("Cw", CwDefault) : CwDefault;
    }
    const std::string hmax = ic.found("hmax") ? ic.wordOr("hmax", "") : std::string("maxDeltaxyz");
    // maxDeltaxyz built on the dictionary it is handed: its deltaCoeff from that dictionary's maxDeltaxyzCoeffs, or the
    // dictionary itself (optionalSubDict), default 2 (maxDeltaxyz.C:114-120)
    auto maxDeltaxyzCoeff = [](const FoamDict& d)
    {
        const FoamDict* c = d.subDict("maxDeltaxyzCoeffs");
        return (c ? *c : d).scalarOr("deltaCoeff", scalar(2));
    };
    if (hmax == "maxDeltaxyz")
    {
        ctl.iddesHmaxCubeRoot = false;
        ctl.iddesHmaxDeltaCoeff = maxDeltaxyzCoeff(ic);
    }
    else if (hmax == "maxDeltaxyzCubeRoot")
    {
        // its two deltas on maxDeltaxyzCubeRootCoeffs, which OpenFOAM requires (dict.subDict, a FatalIOError without it)
        const FoamDict* mc = ic.subDict("maxDeltaxyzCubeRootCoeffs");
        if (!mc)
        {
            throw std::runtime_error("brae: IDDESDelta's hmax maxDeltaxyzCubeRoot needs a maxDeltaxyzCubeRootCoeffs "
                                     "sub-dictionary, as OpenFOAM does (maxDeltaxyzCubeRootLESDelta.C:80-88).");
        }
        ctl.iddesHmaxCubeRoot = true;
        ctl.iddesHmaxDeltaCoeff = maxDeltaxyzCoeff(*mc);
        const FoamDict* cc = mc->subDict("cubeRootVolCoeffs");
        ctl.iddesCubeRootDeltaCoeff = (cc ? *cc : *mc).scalarOr("deltaCoeff", scalar(1));
    }
    else
    {
        throw std::runtime_error("brae: IDDESDelta's hmax '" + hmax + "' is not ported (maxDeltaxyz, maxDeltaxyzCubeRoot); "
                                 "refusing rather than running another filter width under it.");
    }
    return Cw;
}

inline void readTurbulenceModel(
    const FoamDict&        turbProps,
    DeviceSimpleControls&  ctl,
    const LaminarEnvelope& env)
{
        if (!ctl.turbulent) readLaminarModel(turbProps, ctl, env);
        if (ctl.turbulent)
        {
            // simulationType LES: DES/LES models live under an LES{} sub-dict (OF convention). SA-DDES reuses the SA
            // transport (ctl.sa) plus the DES length-scale limiter (ctl.des); only cubeRootVol delta is supported (v1).
            //
            // THE SUB-DICTIONARY IS THE ONE simulationType NAMES: turbulenceModel::New selects RASModel or LESModel by it
            // and never reads the other. This took LES{} whenever the file held one, so occDrivAerRotMesh's RANS stage --
            // `simulationType RAS` with both blocks, as many cases keep them -- ran its kOmegaSSTDDES where OpenFOAM runs
            // kOmegaSST. `simulationType LES` with no LES{} stops OpenFOAM, and is refused here.
            const bool lesType = turbProps.wordOr("simulationType", "laminar") == "LES";
            const FoamDict* les = lesType ? turbProps.subDict("LES") : nullptr;
            if (lesType && !les)
            {
                throw std::runtime_error("brae: constant/turbulenceProperties says `simulationType LES` and holds no LES "
                                         "dictionary; OpenFOAM's LESModel::New reads its model from it and stops");
            }
            if (les)
            {
                const std::string model = turbulenceModelWord(les, "LESModel");
                const bool saIddes  = (model == "SpalartAllmarasIDDES");
                const bool sstIddes = (model == "kOmegaSSTIDDES");
                const bool saDes  = (model == "SpalartAllmarasDDES" || model == "SpalartAllmarasDES" || saIddes);
                const bool smag   = (model == "Smagorinsky");
                const bool wale   = (model == "WALE");
                if (!listHas(lesModelNames(), model))
                    throw std::runtime_error("brae: unsupported LESModel '" + model
                        + "' (Smagorinsky, WALE, SpalartAllmarasDDES/DES/IDDES or kOmegaSSTDDES/DES/IDDES)");
                ctl.modelName = model;
                // LESModel.C:70 reads `turbulence` (default on), and every model listed returns from correct() on `off`
                // (Smagorinsky.C:145, WALE.C:176, SpalartAllmarasBase.C:442, kOmegaSSTBase.C:502) while validate() has
                // already made nut (eddyViscosity.C:119-122). Read only from RAS{} before, so LES/vortexShed under
                // Smagorinsky with `turbulence off` corrected nut every step: 9.9e-01 off OpenFOAM (Arrhenius 5904933).
                // CONTROL BRAE_CONTROL_LES_TURBULENCE_SWITCH_IGNORED=1: the switch unread, as before.
                static const bool lesSwitchIgnored = std::getenv("BRAE_CONTROL_LES_TURBULENCE_SWITCH_IGNORED") != nullptr;
                if (!lesSwitchIgnored)
                {
                    // getOrDefault<Switch>("turbulence", true) (LESModel.C:70)
                    const std::string sw = les->wordOr("turbulence", "true");
                    ctl.turbulenceOn = FoamDict::switchWordsByHand()
                        ? !(sw == "off" || sw == "no" || sw == "false" || sw == "0")
                        : les->switchOr("turbulence", true);
                    if (!ctl.turbulenceOn)
                    {
                        noticeApplied("turbulenceProperties LES/turbulence",
                                      "'" + sw + "' -- the model is FROZEN: nut and the model's fields keep the values "
                                      "validate() made at start-up (OF LESModel correct() returns immediately). This is "
                                      "not the same as simulationType laminar.");
                    }
                }
                const std::string delta = les->wordOr("delta", "cubeRootVol");
                // Each delta reads its deltaCoeff from optionalSubDict(type() + "Coeffs"): the sub-dictionary when the case
                // has one, else the LES dictionary itself (maxDeltaxyz.C:114-121, cubeRootVolDelta.C:101-108). cubeRootVol's
                // was never read: the device took cbrt(V), deltaCoeff 1, whatever the case said -- LES/vortexShed and
                // periodicPlaneChannel say 2.
                if (delta == "maxDeltaxyz")
                {
                    // Under the algebraic sub-grid models the device took cbrt(V) for it: only the SA and SST families
                    // read maxDeltaxyz's width. The width is ported and so is these models' patch nut, but no case holds
                    // the pair against OpenFOAM yet: on LES/vortexShed (2-D, where hmax spans the empty direction) OpenFOAM's
                    // own Smagorinsky run runs away (p 2.7e+06 by step 3 at deltaT 1e-3, Arrhenius 5899516). Refused
                    // rather than run unvalidated.
                    if (smag || wale)
                        throw std::runtime_error("brae: LES delta 'maxDeltaxyz' under " + model + " is not ported on "
                                                 "pimpleFoam's device path (it ran cubeRootVol's cbrt(V)); refusing.");
                    ctl.lesDeltaMax = true;
                    ctl.lesDeltaCoeff = les->optionalSubDict("maxDeltaxyzCoeffs")->scalarOr("deltaCoeff", 2.0);
                }
                else if (delta == "cubeRootVol")
                {
                    ctl.lesCubeRootCoeff = les->optionalSubDict("cubeRootVolCoeffs")->scalarOr("deltaCoeff", 1.0);
                }
                // vanDriest (vanDriestDelta.C:96-140): a geometric delta read from vanDriestCoeffs, its own `delta` and
                // coefficient sub-dictionary there; kappa from this dictionary; Aplus, Cdelta and calcInterval (or its
                // older name updateInterval) from optionalSubDict("vanDriestCoeffs").
                else if (delta == "vanDriest" && !saIddes && !sstIddes)
                {
                    const FoamDict* vc = les->subDict("vanDriestCoeffs");
                    if (!vc)
                        throw std::runtime_error("brae: LES delta 'vanDriest' without `vanDriestCoeffs`, the dictionary "
                                                 "OpenFOAM reads its geometric delta from (vanDriestDelta.C:105-110).");
                    const std::string geo = vc->wordOr("delta", "");
                    if (geo == "cubeRootVol")
                        ctl.lesCubeRootCoeff = vc->optionalSubDict("cubeRootVolCoeffs")->scalarOr("deltaCoeff", 1.0);
                    else if (geo == "maxDeltaxyz")
                    {
                        ctl.lesDeltaMax = true;
                        ctl.lesDeltaCoeff = vc->optionalSubDict("maxDeltaxyzCoeffs")->scalarOr("deltaCoeff", 2.0);
                    }
                    else
                        throw std::runtime_error("brae: vanDriest around the geometric delta '" + geo + "' is not ported "
                                                 "(cubeRootVol, maxDeltaxyz).");
                    ctl.lesVanDriest = true;
                    ctl.vdKappa = les->scalarOr("kappa", 0.41);
                    ctl.vdAplus = vc->scalarOr("Aplus", 26.0);
                    ctl.vdCdelta = vc->scalarOr("Cdelta", 0.158);
                    ctl.vdCalcInterval = static_cast<int>(vc->scalarOr("calcInterval", vc->scalarOr("updateInterval", 1.0)));
                    std::printf("  LES delta vanDriest around %s: kappa=%.4g Aplus=%.4g Cdelta=%.4g calcInterval=%d\n",
                                geo.c_str(), ctl.vdKappa, ctl.vdAplus, ctl.vdCdelta, ctl.vdCalcInterval);
                }
                else if (!saIddes && !sstIddes && delta != "cubeRootVol")   // the IDDES models take IDDESDelta alone (below)
                    // Refused, not substituted: the filter width IS the model on an LES, and this used to
                    // print a warning and run cubeRootVol under the case's own `delta` (item 16e).
                    throw std::runtime_error("brae: LES delta '" + delta + "' is not ported (cubeRootVol, "
                                             "maxDeltaxyz, vanDriest); refusing rather than running cubeRootVol under it.");
                const FoamDict* dc = les->subDict(model + "Coeffs");
                if (wale)   // WALE: the other ALGEBRAIC sub-grid nut. Same slot as Smagorinsky -- no transport
                {           // scalar, no DES limiter -- only the velocity scale differs (see WaleCoeffs).
                    ctl.les = true;
                    ctl.wale = true;
                    if (dc) { ctl.waleCoeffs.Ck = dc->scalarOr("Ck", ctl.waleCoeffs.Ck);
                              ctl.waleCoeffs.Ce = dc->scalarOr("Ce", ctl.waleCoeffs.Ce);
                              ctl.waleCoeffs.Cw = dc->scalarOr("Cw", ctl.waleCoeffs.Cw); }
                    std::printf("  WALE (LES, delta=%s): Ck=%.4g Cw=%.4g\n",
                                ctl.lesDeltaMax ? "maxDeltaxyz" : "cubeRootVol",
                                ctl.waleCoeffs.Ck, ctl.waleCoeffs.Cw);
                    return;
                }
                if (smag)   // pure LES Smagorinsky: ALGEBRAIC sub-grid nut (no transport scalar, no DES length-scale limiter)
                {
                    ctl.les = true;
                    if (dc) { ctl.smagCoeffs.Ck = dc->scalarOr("Ck", ctl.smagCoeffs.Ck);
                              ctl.smagCoeffs.Ce = dc->scalarOr("Ce", ctl.smagCoeffs.Ce); }
                    std::printf("  Smagorinsky (LES, delta=%s): Ck=%.4g Ce=%.4g (equivalent Cs=%.4g)\n",
                                ctl.lesDeltaMax ? "maxDeltaxyz" : "cubeRootVol",
                                ctl.smagCoeffs.Ck, ctl.smagCoeffs.Ce, ctl.smagCoeffs.Cs());
                    return;
                }
                ctl.des = true;
                if (saDes)   // SA-DDES/IDDES: reuse the SA transport + the DES length-scale limiter
                {
                    ctl.sa = true;
                    ctl.iddes = saIddes;   // IDDES -> the improved (WMLES) length scale (maxDeltaxyz + blending); else plain DDES
                    // THE MODEL'S COEFFICIENTS COME FROM LESDict_.optionalSubDict(type + "Coeffs") (LESModel.C:72):
                    // the `<model>Coeffs` sub-dictionary when there is one, else LES{} itself. Read through `dc`
                    // (the sub-dictionary alone) a coefficient written bare in LES{} ran at its default, and a
                    // refusal keyed on it was never reached.
                    const FoamDict* sc = les->optionalSubDict(model + "Coeffs");
                    ctl.saCoeffs.CDES = sc->scalarOr("CDES", ctl.saCoeffs.CDES);
                    // SpalartAllmarasDES has no delay function: dTilda = min(psi CDES delta, y) (SpalartAllmarasDES.C:120-132).
                    // It ran DDES's shielded dTilda under its own name. See tests/pimple_des_step_vs_openfoam.sh. CONTROL
                    // BRAE_CONTROL_DES_AS_DDES=1: DDES's, as before.
                    static const bool saDesAsDdes = std::getenv("BRAE_CONTROL_DES_AS_DDES") != nullptr;
                    ctl.saCoeffs.plainDES = (model == "SpalartAllmarasDES") && !saDesAsDdes;
                    // fwStar is SpalartAllmarasDES's (SpalartAllmarasDES.C:220-228) and feeds psi, which every
                    // model of the family multiplies its LES length by
                    ctl.saCoeffs.fwStar = sc->scalarOr("fwStar", ctl.saCoeffs.fwStar);
                    // ...and three switches of the family brae runs at their defaults alone, each looked up literally
                    // (SpalartAllmarasDES.C:195-217, Switch.C:174-182)
                    if (!sc->literalSwitchOr("lowReCorrection", true))
                    {
                        throw std::runtime_error(
                            "brae: " + model + " with `lowReCorrection false` is not ported: psi is then the Zero "
                            "field OpenFOAM constructs (SpalartAllmarasDES.C:49-63), and brae's psi is the "
                            "low-Re correction. Refusing rather than running the correction under it.");
                    }
                    if (sc->literalSwitchOr("useSigma", false))
                    {
                        throw std::runtime_error(
                            "brae: " + model + " with `useSigma true` is not ported: Stilda is then built from "
                            "the sigma velocity-gradient invariant (SpalartAllmarasDES.C:95-120). Refusing "
                            "rather than running the vorticity form under it.");
                    }
                    if (sc->literalSwitchOr("ft2", false))
                    {
                        throw std::runtime_error(
                            "brae: " + model + " with `ft2 true` is not ported: the ft2 laminar-suppression "
                            "term (SpalartAllmarasBase.C:76-100, :289-296) is not implemented. Refusing "
                            "rather than running the model without it.");
                    }
                    // OF v2412 SpalartAllmarasDDES carries a `shielding` selector (standard | ZDES2020). ZDES2020 (Deck &
                    // Renard 2020) multiplies the standard fd by a second shielding built from grad(nuTilda).n and
                    // grad(|curl U|).n -- a different model, not a coefficient. Only SpalartAllmarasDDES reads it and its
                    // coefficients Cd1-Cd4, betaZDES and usefP2 (SpalartAllmarasDDES.C:206-275); SpalartAllmarasDES and
                    // SpalartAllmarasIDDES (which derives from SpalartAllmarasDES) read none of them, so there an entry of
                    // these names is ignored, as OpenFOAM ignores it. shielding is an Enum read with getOrDefault, its key
                    // found literally (Enum.C:179-219). CONTROL BRAE_CONTROL_SA_SHIELDING_ANY_MODEL=1: read under every
                    // model of the family, through patterns, as before
                    static const bool shieldAny = [] {
                        const bool c = std::getenv("BRAE_CONTROL_SA_SHIELDING_ANY_MODEL") != nullptr;
                        if (c)
                        {
                            std::printf("CONTROL BRAE_CONTROL_SA_SHIELDING_ANY_MODEL INJECTED: the DDES shielding is read "
                                        "under every SpalartAllmaras DES model, through patterns; this run's numbers are "
                                        "deliberately wrong\n");
                            std::fflush(stdout);
                        }
                        return c;
                    }();
                    // Every SpalartAllmarasDDES reads usefP2, whatever its shielding (SpalartAllmarasDDES.C:267-274)
                    if (model == "SpalartAllmarasDDES" && !FoamDict::switchWordsByHand())
                    {
                        (void)sc->literalSwitchOr("usefP2", false);
                    }
                    // shielding and its coefficients come from coeffDict_ too (SpalartAllmarasDDES.C:207-274)
                    // CONTROL BRAE_CONTROL_DDES_COEFFS_SUBDICT_ONLY=1: from the Coeffs sub-dictionary alone, as before
                    static const bool zSubOnly = std::getenv("BRAE_CONTROL_DDES_COEFFS_SUBDICT_ONLY") != nullptr;
                    const FoamDict* zc = zSubOnly ? dc : sc;
                    if (zc && (model == "SpalartAllmarasDDES" || shieldAny))
                    {
                        std::string sh = "standard";
                        if (shieldAny)
                        {
                            sh = zc->wordOr("shielding", "standard");
                        }
                        else
                        {
                            for (const auto& b : zc->subs)
                            {
                                if (b.first == "shielding")
                                    throw std::runtime_error(
                                        "brae: " + model + ": Attempt to return stream of primitives from a dictionary "
                                        "entry shielding, where OpenFOAM stops (dictionaryEntry.C:70-79)");
                            }
                            for (const auto& l : zc->leaves)
                            {
                                if (l.first == "shielding" && !l.second.empty())
                                {
                                    sh = l.second.front();
                                }
                            }
                        }
                        ctl.saCoeffs.Cd1 = zc->scalarOr("Cd1", ctl.saCoeffs.Cd1);
                        ctl.saCoeffs.Cd2 = zc->scalarOr("Cd2", ctl.saCoeffs.Cd2);
                        if (sh == "ZDES2020")
                        {
                            if (saIddes)
                                throw std::runtime_error(
                                    "brae: `shielding ZDES2020` under SpalartAllmarasIDDES -- IDDES uses its own "
                                    "length scale and never evaluates the DDES shielding function, so the entry "
                                    "would have no effect. Remove it or select SpalartAllmarasDDES.");
                            ctl.saCoeffs.zdes     = true;
                            ctl.saCoeffs.Cd3      = zc->scalarOr("Cd3", ctl.saCoeffs.Cd3);
                            ctl.saCoeffs.Cd4      = zc->scalarOr("Cd4", ctl.saCoeffs.Cd4);
                            ctl.saCoeffs.betaZDES = zc->scalarOr("betaZDES", ctl.saCoeffs.betaZDES);
                            // Switch::getOrAddToDict (SpalartAllmarasDDES.C:267-274)
                            const std::string fp2 = zc->wordOr("usefP2", "false");
                            ctl.saCoeffs.usefP2   = FoamDict::switchWordsByHand()
                                ? (fp2 == "true" || fp2 == "yes" || fp2 == "on" || fp2 == "1")
                                : zc->literalSwitchOr("usefP2", false);
                        }
                        else if (sh != "standard" && shieldAny)
                            throw std::runtime_error(
                                "brae: SpalartAllmarasDDES `shielding " + sh + "` is not implemented "
                                "(brae has `standard` and `ZDES2020`). The shielding function decides where "
                                "the model leaves RANS for LES, so running another one is a different answer.");
                        else if (sh != "standard")
                            throw std::runtime_error(
                                "brae: " + model + ": Lookup:shielding enumeration " + sh + " is not in enumeration: "
                                "(standard ZDES2020), where OpenFOAM stops (SpalartAllmarasDDES.C:206-214, "
                                "Enum.C:209-215)");
                    }
                    if (saIddes)
                    {
                        if (delta != "IDDESDelta")   // SpalartAllmarasIDDES.C:43-47, from its constructor (:211)
                            throw std::runtime_error("brae: SpalartAllmarasIDDES with `delta " + delta + "`: The delta function must "
                                                     "be set to a IDDESDelta -based model, as OpenFOAM stops (SpalartAllmarasIDDES.C:43-47)");
                        // SpalartAllmarasIDDES's own five (SpalartAllmarasIDDES.C:165-209; defaults 8, 3, 3.55,
                        // 1.63, true -- SpalartAllmarasCoeffs carries them).
                        // BRAE_CONTROL_SA_IDDES_SST_DEFAULTS=1 starts from 20 / 5 / 1.87, kOmegaSSTIDDES's, which
                        // this reader used until 2026-10-06 -- the gate's control.
                        if (std::getenv("BRAE_CONTROL_SA_IDDES_SST_DEFAULTS") != nullptr)
                        {
                            std::printf("  *** CONTROL MODE: SpalartAllmarasIDDES starts from kOmegaSSTIDDES's Cdt1, "
                                        "Cl and Ct. This run is deliberately wrong. ***\n");
                            ctl.saCoeffs.Cdt1 = 20.0;
                            ctl.saCoeffs.Cl = 5.0;
                            ctl.saCoeffs.Ct = 1.87;
                        }
                        ctl.saCoeffs.Cdt1 = sc->scalarOr("Cdt1", ctl.saCoeffs.Cdt1);
                        ctl.saCoeffs.Cdt2 = sc->scalarOr("Cdt2", ctl.saCoeffs.Cdt2);
                        ctl.saCoeffs.Cl = sc->scalarOr("Cl", ctl.saCoeffs.Cl);
                        ctl.saCoeffs.Ct = sc->scalarOr("Ct", ctl.saCoeffs.Ct);
                        // a literal lookup (SpalartAllmarasIDDES.C:203-207)
                        ctl.saCoeffs.fe = sc->literalSwitchOr("fe", ctl.saCoeffs.fe);
                        // Cw and hmax are IDDESDelta's (readIddesDelta)
                        ctl.saCoeffs.Cw = readIddesDelta(*les, dc, ctl.saCoeffs.Cw, ctl);
                    }
                    if (saIddes)
                        std::printf("  %s (SA-IDDES, delta=IDDESDelta [hmax %s, hwn]): CDES=%.4g Cdt1=%.4g "
                                    "Cdt2=%.4g Cl=%.4g Ct=%.4g fe=%s fwStar=%.4g Cw=%.4g kappa=%.4g Cv1=%.3g\n",
                                    model.c_str(), ctl.iddesHmaxCubeRoot ? "maxDeltaxyzCubeRoot" : "maxDeltaxyz",
                                    ctl.saCoeffs.CDES, ctl.saCoeffs.Cdt1, ctl.saCoeffs.Cdt2,
                                    ctl.saCoeffs.Cl, ctl.saCoeffs.Ct, ctl.saCoeffs.fe ? "true" : "false",
                                    ctl.saCoeffs.fwStar, ctl.saCoeffs.Cw, ctl.saCoeffs.kappa, ctl.saCoeffs.Cv1);
                    else
                        std::printf("  %s (SA-DES, delta=%s, shielding=%s): CDES=%.4g kappa=%.4g Cb1=%.4g Cw1=%.4g Cv1=%.3g\n",
                                    model.c_str(), ctl.lesDeltaMax ? "maxDeltaxyz" : "cubeRootVol",
                                    ctl.saCoeffs.zdes ? "ZDES2020" : "standard", ctl.saCoeffs.CDES, ctl.saCoeffs.kappa, ctl.saCoeffs.Cb1, ctl.saCoeffs.Cw1(), ctl.saCoeffs.Cv1);
                }
                else         // kOmegaSST-DDES/IDDES: reuse the kOmegaSST transport + the DES factor on the k destruction
                {
                    ctl.sst = true;
                    ctl.iddes = sstIddes;   // IDDES -> the improved (WMLES) length scale (maxDeltaxyz + blending); else plain DDES
                    // The model's coefficients, the frequency inlet's Cmu with them, come from LES.optionalSubDict(type()
                    // + "Coeffs") (LESModel.C:72): kOmegaSSTDDESCoeffs for kOmegaSSTDDES. Read from kOmegaSSTCoeffs, which
                    // OpenFOAM never looks up here, a case's kOmegaSSTDDESCoeffs { Cmu 0.12; } ran at 0.09; see
                    // tests/pimple_tjunction_sst_vs_openfoam.sh arm D2. CONTROL BRAE_CONTROL_SST_DES_COEFFS_RAS_NAME=1:
                    // kOmegaSSTCoeffs, as before.
                    static const bool desCoeffsRasName = std::getenv("BRAE_CONTROL_SST_DES_COEFFS_RAS_NAME") != nullptr;
                    readKOmegaSSTCoeffs(les, ctl.ksstCoeffs, desCoeffsRasName ? std::string("kOmegaSSTCoeffs") : model + "Coeffs");
                    refuseUncarriedSSTSwitches(les, model + "Coeffs", model);
                    if (dc) { ctl.ksstCoeffs.CDES1 = dc->scalarOr("CDES1", ctl.ksstCoeffs.CDES1);
                              ctl.ksstCoeffs.CDES2 = dc->scalarOr("CDES2", ctl.ksstCoeffs.CDES2); }
                    // useSigma rebuilds S2 and GbyNu0 from the sigma invariant and moves DDES's Cd1 to 22 (kOmegaSSTDES.C:193-200,
                    // kOmegaSSTDDES.C:57-86, 163-176): not carried, so refused rather than run without it
                    const FoamDict* sdc = les->optionalSubDict(model + "Coeffs");
                    // a literal lookup (kOmegaSSTDES.C:195-199)
                    if (sdc->literalSwitchOr("useSigma", false))
                        throw std::runtime_error("brae: " + model + " with `useSigma true` is not ported (the sigma invariant "
                                                 "in S2 and GbyNu0, kOmegaSSTDDES.C:57-86); refusing rather than running "
                                                 "without it");
                    if (std::getenv("BRAE_CONTROL_DES_GBYNU_LIMITED") != nullptr)
                        std::printf("CONTROL BRAE_CONTROL_DES_GBYNU_LIMITED INJECTED: %s takes kOmegaSSTBase's GbyNu "
                                    "limit; deliberately wrong\n", model.c_str());
                    KOmegaSSTCoeffs& c = ctl.ksstCoeffs;
                    const KOmegaSSTCoeffs def;
                    if (!sstIddes)
                    {
                        // kOmegaSSTDES/DDES: CDESkom, CDESkeps (kOmegaSSTDES.C:211-228), Cd1, Cd2 (kOmegaSSTDDES.C:163-187); walls keep the patch's kappa, E
                        // CONTROL BRAE_CONTROL_SST_DES_OLD_COEFFS=1: CDES1/CDES2, the dictionary's kappa and E on the walls. BRAE_CONTROL_DES_AS_DDES=1: DES with fd
                        static const bool oldCoeffs = std::getenv("BRAE_CONTROL_SST_DES_OLD_COEFFS") != nullptr;
                        static const bool desAsDdes = std::getenv("BRAE_CONTROL_DES_AS_DDES") != nullptr;
                        c.Cd1 = sdc->scalarOr("Cd1", def.Cd1);
                        c.Cd2 = sdc->scalarOr("Cd2", def.Cd2);
                        c.desShielded = (model == "kOmegaSSTDDES") || desAsDdes;
                        if (oldCoeffs)
                        {
                            c.CDESkom = c.CDES1;
                            c.CDESkeps = c.CDES2;
                            c.kappa = c.desKappa;
                            c.E = sdc->scalarOr("E", def.E);
                        }
                        else
                        {
                            c.CDESkom = sdc->scalarOr("CDESkom", def.CDESkom);
                            c.CDESkeps = sdc->scalarOr("CDESkeps", def.CDESkeps);
                            c.kappa = def.kappa;
                            c.E = def.E;
                        }
                    }
                    else
                    {
                        // kOmegaSSTIDDES: CDESkom, CDESkeps, kappa (kOmegaSSTDES.C:202-228), Cdt1, Cdt2, Cl, Ct, fe (kOmegaSSTIDDES.C:160-204)
                        // CONTROL BRAE_CONTROL_SST_IDDES_OLD_COEFFS=1: CDES1/CDES2, Cdt1/Cl/Ct from <model>Coeffs alone, the old length scale
                        // and kOmegaSSTBase's GbyNu limit
                        if (delta != "IDDESDelta")   // kOmegaSSTIDDES.C:43-47
                            throw std::runtime_error("brae: kOmegaSSTIDDES with `delta " + delta + "`: The delta function must be "
                                                     "set to a IDDESDelta -based model, as OpenFOAM stops (kOmegaSSTIDDES.C:43-47)");
                        if (sstIddesOldCoeffs())
                        {
                            std::printf("CONTROL BRAE_CONTROL_SST_IDDES_OLD_COEFFS INJECTED: kOmegaSSTIDDES reads CDES1/CDES2 "
                                        "and runs the length scale before the omega solve and the limited GbyNu; "
                                        "deliberately wrong\n");
                            c.CDESkom = c.CDES1;
                            c.CDESkeps = c.CDES2;
                            if (dc)
                            {
                                c.Cdt1 = dc->scalarOr("Cdt1", c.Cdt1);
                                c.Cl   = dc->scalarOr("Cl",   c.Cl);
                                c.Ct   = dc->scalarOr("Ct",   c.Ct);
                            }
                        }
                        else
                        {
                            c.CDESkom = sdc->scalarOr("CDESkom", def.CDESkom);
                            c.CDESkeps = sdc->scalarOr("CDESkeps", def.CDESkeps);
                            c.Cdt1 = sdc->scalarOr("Cdt1", def.Cdt1);
                            c.Cdt2 = sdc->scalarOr("Cdt2", def.Cdt2);
                            c.Cl = sdc->scalarOr("Cl", def.Cl);
                            c.Ct = sdc->scalarOr("Ct", def.Ct);
                            // a literal lookup (kOmegaSSTIDDES.C:196-203, Switch.C:174-182)
                            c.iddesFe = sdc->literalSwitchOr("fe", def.iddesFe);
                        }
                        // Cw and hmax are IDDESDelta's (readIddesDelta)
                        c.Cw = readIddesDelta(*les, dc, c.Cw, ctl);
                    }
                    if (sstIddes)
                        std::printf("  %s (kOmegaSST-IDDES, delta=IDDESDelta [hmax %s, hwn]): CDESkom=%.4g CDESkeps=%.4g kappa=%.4g "
                                    "Cdt1=%.4g Cdt2=%.4g Cl=%.4g Ct=%.4g fe=%s Cw=%.4g betaStar=%.4g\n",
                                    model.c_str(), ctl.iddesHmaxCubeRoot ? "maxDeltaxyzCubeRoot" : "maxDeltaxyz", c.CDESkom,
                                    c.CDESkeps, c.desKappa, c.Cdt1, c.Cdt2, c.Cl, c.Ct, c.iddesFe ? "on" : "off", c.Cw, c.betaStar);
                    else
                        std::printf("  %s (kOmegaSST-%s, delta=%s): CDESkom=%.4g CDESkeps=%.4g kappa=%.4g%s betaStar=%.4g a1=%.4g\n",
                                    model.c_str(), ctl.ksstCoeffs.desShielded ? "DDES" : "DES",
                                    ctl.lesDeltaMax ? "maxDeltaxyz" : "cubeRootVol", ctl.ksstCoeffs.CDESkom, ctl.ksstCoeffs.CDESkeps,
                                    ctl.ksstCoeffs.desKappa,
                                    ctl.ksstCoeffs.desShielded ? (" Cd1=" + std::to_string(ctl.ksstCoeffs.Cd1) + " Cd2="
                                                                  + std::to_string(ctl.ksstCoeffs.Cd2)).c_str() : "",
                                    ctl.ksstCoeffs.betaStar, ctl.ksstCoeffs.a1);
                }
                // The DES arms reuse the kOmegaSST/SA transport and bound with it, and their floors
                // come from LES{} rather than RAS{} (LESModel.C:82-111). This return is why a RAS-only
                // read would never have reached them.
                readTurbulenceMinima(les, ctl.ksstCoeffs.kMin, ctl.keCoeffs.epsilonMin, ctl.ksstCoeffs.omegaMin);
                ctl.keCoeffs.kMin = ctl.ksstCoeffs.kMin;
                return;
            }
            const FoamDict* ras = turbProps.subDict("RAS");
            // OF Switch: yes/no/on/off/true/false/1/0. Default true when absent (RASModel.C:70).
            if (ras)
            {
                const std::string sw = ras->wordOr("turbulence", "true");
                ctl.turbulenceOn = FoamDict::switchWordsByHand()
                    ? !(sw == "off" || sw == "no" || sw == "false" || sw == "0")
                    : ras->switchOr("turbulence", true);
                // Read BEFORE the turbulence-off early exit below: OpenFOAM constructs kMin_ and bounds
                // in the model constructor whether or not `turbulence` is on (RASModel.C:73 runs
                // regardless of :70), so a frozen case still carries the case's floors.
                readTurbulenceMinima(ras, ctl.keCoeffs.kMin, ctl.keCoeffs.epsilonMin, ctl.ksstCoeffs.omegaMin);
                ctl.ksstCoeffs.kMin = ctl.keCoeffs.kMin;
                if (!ctl.turbulenceOn)
                    noticeApplied("turbulenceProperties RAS/turbulence",
                                  "'" + sw + "' -- the model is FROZEN: k/epsilon|omega/nut keep their initial "
                                  "values and momentum uses that frozen nut (OF RASModel::correct() returns "
                                  "immediately). This is not the same as simulationType laminar.");
            }
            const std::string model = turbulenceModelWord(ras, "RASModel");
            ctl.lm  = (model == "kOmegaSSTLM");                 // Langtry-Menter transition = kOmegaSST + gamma-ReThetat
            ctl.sst = (model == "kOmegaSST") || ctl.lm;
            ctl.sa  = (model == "SpalartAllmaras");
            const bool rke = (model == "realizableKE");
            const bool rng = (model == "RNGkEpsilon");
            if (!listHas(rasModelNames(), model))
                throw std::runtime_error("brae: unsupported RASModel '" + model + "' (kEpsilon, RNGkEpsilon, realizableKE, kOmegaSST, kOmegaSSTLM or SpalartAllmaras)");
            ctl.modelName = model;
            if (ctl.sa)
            {
                // Every coefficient from the model's coeffDict, as SpalartAllmarasBase.C:205-312 reads
                // them (getOrAddToDict on optionalSubDict("SpalartAllmarasCoeffs"), i.e. the RAS dict
                // itself when the sub-dictionary is absent). This block took the defaults whatever the
                // case wrote (item 16d). ft2's term (ck, Ct3, Ct4) is not implemented, so a case that
                // switches it on is refused rather than run without it.
                const FoamDict* sc = ras ? ras->optionalSubDict("SpalartAllmarasCoeffs") : nullptr;
                SpalartAllmarasCoeffs& c = ctl.saCoeffs;
                if (sc)
                {
                    c.sigmaNut = sc->scalarOr("sigmaNut", c.sigmaNut);
                    c.kappa    = sc->scalarOr("kappa",    c.kappa);
                    c.Cb1      = sc->scalarOr("Cb1",      c.Cb1);
                    c.Cb2      = sc->scalarOr("Cb2",      c.Cb2);
                    c.Cw2      = sc->scalarOr("Cw2",      c.Cw2);
                    c.Cw3      = sc->scalarOr("Cw3",      c.Cw3);
                    c.Cv1      = sc->scalarOr("Cv1",      c.Cv1);
                    c.Cs       = sc->scalarOr("Cs",       c.Cs);
                    // Switch::getOrAddToDict (SpalartAllmarasBase.C:288-295)
                    const std::string ft2 = sc->wordOr("ft2", "false");
                    if (FoamDict::switchWordsByHand() ? (ft2 == "true" || ft2 == "yes" || ft2 == "on" || ft2 == "1")
                                                      : sc->literalSwitchOr("ft2", false))
                        throw std::runtime_error("brae: SpalartAllmarasCoeffs ft2 is on; the ft2 laminar-suppression "
                                                 "term (ck, Ct3, Ct4 in SpalartAllmarasBase.C) is not implemented. "
                                                 "Refusing rather than running the model without it.");
                }
                std::printf("  SpalartAllmaras%s: sigmaNut=%.4g kappa=%.4g Cb1=%.4g Cb2=%.4g Cw1=%.4g Cw2=%.3g Cw3=%.3g Cv1=%.3g Cs=%.3g\n",
                            sc ? " (coeffDict)" : " (OF defaults)",
                            c.sigmaNut, c.kappa, c.Cb1, c.Cb2, c.Cw1(), c.Cw2, c.Cw3, c.Cv1, c.Cs);
            }
            else if (ctl.sst)
            {
                // kOmegaSST coefficients from the model's own dictionary, RAS.optionalSubDict(type() + "Coeffs") (RASModel.C:72),
                // absent keys keeping OpenFOAM's defaults. For kOmegaSSTLM that is kOmegaSSTLMCoeffs: kOmegaSSTBase reads its
                // constants from this->coeffDict_ (kOmegaSSTBase.C:260-430), the same dictionary kOmegaSSTLM's own ca1..
                // maxLambdaIter come from (kOmegaSSTLM.C:372-427). brae read kOmegaSSTCoeffs for both, so an LM case's
                // `kOmegaSSTLMCoeffs { a1 ...; }` was never read and a `kOmegaSSTCoeffs` OpenFOAM ignores ran.
                // CONTROL BRAE_CONTROL_SST_LM_COEFFS_SST_NAME=1: kOmegaSSTCoeffs for kOmegaSSTLM, as before.
                static const bool lmCoeffsSstName = std::getenv("BRAE_CONTROL_SST_LM_COEFFS_SST_NAME") != nullptr;
                if (ctl.lm && lmCoeffsSstName)
                {
                    std::printf("CONTROL BRAE_CONTROL_SST_LM_COEFFS_SST_NAME INJECTED: kOmegaSSTLM's SST constants come from "
                                "kOmegaSSTCoeffs; this run's numbers are deliberately wrong\n");
                    std::fflush(stdout);
                }
                const std::string sstCoeffsName = (ctl.lm && !lmCoeffsSstName) ? "kOmegaSSTLMCoeffs" : "kOmegaSSTCoeffs";
                readKOmegaSSTCoeffs(ras, ctl.ksstCoeffs, sstCoeffsName);
                refuseUncarriedSSTSwitches(ras, sstCoeffsName, ctl.lm ? "kOmegaSSTLM" : "kOmegaSST");
                const KOmegaSSTCoeffs& c = ctl.ksstCoeffs;
                std::printf("  kOmegaSSTCoeffs: a1=%.4g betaStar=%.4g alphaK1=%.4g alphaOmega1=%.4g gamma1=%.4g beta1=%.4g\n",
                            c.a1, c.betaStar, c.alphaK1, c.alphaOmega1, c.gamma1, c.beta1);
                if (ctl.lm)
                {
                    readKOmegaSSTLMCoeffs(ras, ctl.lmCoeffs);
                    const KOmegaSSTLMCoeffs& l = ctl.lmCoeffs;
                    std::printf("  kOmegaSSTLMCoeffs: ca1=%.4g ca2=%.4g ce1=%.4g ce2=%.4g cThetat=%.4g sigmaThetat=%.4g "
                                "lambdaErr=%.4g maxLambdaIter=%d\n",
                                l.ca1, l.ca2, l.ce1, l.ce2, l.cThetat, l.sigmaThetat, l.lambdaErr, l.maxLambdaIter);
                }
            }
            else
            {
                // k-eps coefficients from the model's coeffDict_ (rasCoeffDict); kappa and E stay the wall functions' own.
                KEpsilonCoeffs& c = ctl.keCoeffs;
                if (rke)   // realizableKE: variable Cmu + strain production; OF defaults A0=4, C2=1.9, sigmak=1, sigmaEps=1.2
                {
                    c.realizable = true;
                    c.A0 = 4.0;
                    c.C2 = 1.9;
                    c.sigmaK = 1.0;
                    c.sigmaEps = 1.2;
                    // realizableKE.C:151-182: A0 C2 sigmak sigmaEps from coeffDict_ (rasCoeffDict); no kappa, no E
                    if (const FoamDict* rkc = rasCoeffDict(ras, "realizableKE"))
                    {
                        c.A0 = rkc->scalarOr("A0", c.A0);
                        c.C2 = rkc->scalarOr("C2", c.C2);
                        c.sigmaK = rkc->scalarOr("sigmak", c.sigmaK);
                        c.sigmaEps = rkc->scalarOr("sigmaEps", c.sigmaEps);
                        readWallKappaEFromModel(rkc, c.kappa, c.E);
                        ctl.realizableDictCmu = rkc->scalarOr("Cmu", scalar(-1));
                    }
                    std::printf("  realizableKECoeffs: A0=%.4g C2=%.4g sigmak=%.4g sigmaEps=%.4g kappa=%.4g E=%.4g (variable Cmu)\n",
                                c.A0, c.C2, c.sigmaK, c.sigmaEps, c.kappa, c.E);
                }
                else if (rng)
                {
                    // RNGkEpsilon: EVERY coefficient differs from the standard model, not just the extra R
                    // term -- Cmu 0.0845 (not 0.09) feeds nut and the nut wall functions too, so reading
                    // the RNG model with kEpsilon's defaults would be wrong even where R happens to vanish.
                    c.rng = true;
                    c.Cmu = 0.0845;
                    c.C1 = 1.42;
                    c.C2 = 1.68;
                    // C3 0, OpenFOAM v2412's default (RNGkEpsilon.C:129-137, getOrAddToDict "C3" 0). It was -0.33: C3 multiplies
                    // divU in epsilon's SuSp (:287), zero on an incompressible flow, so simpleFoam and pimpleFoam never saw it;
                    // rhoSimpleFoam's RNG rows were 6.6e-05 from OpenFOAM at the defaults (tests/bc_rows/rows_wfcoeff.py).
                    // CONTROL BRAE_CONTROL_RNG_C3_DEFAULT=1: -0.33, as before. Deliberately wrong
                    static const bool rngC3Old = std::getenv("BRAE_CONTROL_RNG_C3_DEFAULT") != nullptr;
                    c.C3 = rngC3Old ? scalar(-0.33) : scalar(0);
                    if (rngC3Old)
                    {
                        std::printf("  *** CONTROL MODE: RNGkEpsilon's C3 defaults to -0.33, not OpenFOAM's 0. This run is "
                                    "deliberately wrong. ***\n");
                    }
                    c.sigmaK = 0.71942;
                    c.sigmaEps = 0.71942;
                    // RNGkEpsilon.C:104-171: Cmu C1 C2 C3 sigmak sigmaEps eta0 beta from coeffDict_ (rasCoeffDict); no kappa,
                    // no E
                    if (const FoamDict* rgc = rasCoeffDict(ras, "RNGkEpsilon"))
                    {
                        c.Cmu = rgc->scalarOr("Cmu", c.Cmu);
                        c.C1 = rgc->scalarOr("C1", c.C1);
                        c.C2 = rgc->scalarOr("C2", c.C2);
                        c.C3 = rgc->scalarOr("C3", c.C3);
                        c.sigmaK = rgc->scalarOr("sigmak", c.sigmaK);
                        c.sigmaEps = rgc->scalarOr("sigmaEps", c.sigmaEps);
                        c.eta0 = rgc->scalarOr("eta0", c.eta0);
                        c.beta = rgc->scalarOr("beta", c.beta);
                        readWallKappaEFromModel(rgc, c.kappa, c.E);
                    }
                    std::printf("  RNGkEpsilonCoeffs: Cmu=%.4g C1=%.4g C2=%.4g C3=%.4g sigmak=%.5g sigmaEps=%.5g "
                                "eta0=%.4g beta=%.4g kappa=%.4g E=%.4g\n",
                                c.Cmu, c.C1, c.C2, c.C3, c.sigmaK, c.sigmaEps, c.eta0, c.beta, c.kappa, c.E);
                }
                else
                {
                    const FoamDict* kec = readKEpsilonCoeffsDict(ras, c);
                    std::printf("  kEpsilonCoeffs%s: Cmu=%.4g C1=%.4g C2=%.4g C3=%.4g sigmak=%.4g sigmaEps=%.4g kappa=%.4g E=%.4g\n",
                                kec ? " (from dict)" : " (OF defaults)", c.Cmu, c.C1, c.C2, c.C3, c.sigmaK, c.sigmaEps, c.kappa, c.E);
                }
            }
        }
}

// nutTabulatedWallFunction's uniformInterpolationTable, read as its IOobject constructor reads it
// (uniformInterpolationTable.C:52-79): an IOdictionary (MUST_READ: a missing file stops OpenFOAM), data a List<scalar>
// (`(a b ...)` or `n (a b ...)`), x0 and dx required, log10 and bound Switches false unless given; checkTable wants at least
// two values (:33-43). dx must be nonzero for interpolate's interval index (:173), which OpenFOAM divides by unchecked.
inline void readUPlusTable(
    const std::string& path,
    const std::string& name,
    UPlusTableCase&    table,
    std::vector<scalar>& data)
{
    const std::string who = "brae: nutTabulatedWallFunction's uPlusTable " + name + " (" + path + "): ";
    if (!std::ifstream(path).good())
    {
        throw std::runtime_error(who + "cannot open the file, which OpenFOAM requires (MUST_READ).");
    }
    const FoamDict d = readDict(path);
    const std::vector<std::string>* v = d.find("data");
    if (!v)
    {
        throw std::runtime_error(who + "Entry 'data' not found.");
    }
    data.clear();
    long declared = -1;
    bool open = false;
    bool closed = false;
    for (const std::string& t : *v)
    {
        if (t == "(" && !open)
        {
            open = true;
            continue;
        }
        if (t == ")" && open && !closed)
        {
            closed = true;
            continue;
        }
        char* end = nullptr;
        const double x = std::strtod(t.c_str(), &end);
        if (end == t.c_str() || *end != '\0' || closed || (!open && declared >= 0))
        {
            throw std::runtime_error(who + "entry 'data' is not a list of numbers (token `" + t + "`).");
        }
        if (open)
        {
            data.push_back(static_cast<scalar>(x));
        }
        else
        {
            declared = static_cast<long>(x);
        }
    }
    if (!open || !closed || (declared >= 0 && static_cast<std::size_t>(declared) != data.size()))
    {
        throw std::runtime_error(who + "entry 'data' is not a list of numbers.");
    }
    if (!d.find("x0"))
    {
        throw std::runtime_error(who + "Entry 'x0' not found.");
    }
    if (!d.find("dx"))
    {
        throw std::runtime_error(who + "Entry 'dx' not found.");
    }
    table.x0 = d.scalarOr("x0", 0);
    table.dx = d.scalarOr("dx", 1);
    table.log10 = d.switchOr("log10", false) ? 1 : 0;
    table.bound = d.switchOr("bound", false) ? 1 : 0;
    // CONTROL BRAE_CONTROL_UPLUS_TABLE_BOUND=1: the table is clamped inside its range (bound 2, uPlusTableValue) where
    // OpenFOAM stops outside it (uniformInterpolationTable.C:150-170), so brae runs on past the stop. `bound true` itself
    // would not do: its clamp rounds back to xMax, which brae refuses (measured on the outOfTable rows, Arrhenius 6892032).
    // Deliberately wrong
    static const bool boundControl = std::getenv("BRAE_CONTROL_UPLUS_TABLE_BOUND") != nullptr;
    if (boundControl && !table.bound)
    {
        std::printf("  *** CONTROL MODE: the uPlusTable %s is clamped inside its range where OpenFOAM stops outside it. "
                    "This run is deliberately wrong. ***\n", name.c_str());
        table.bound = 2;
    }
    table.n = static_cast<int>(data.size());
    if (table.n < 2)
    {
        throw std::runtime_error(who + "must have at least 2 values (uniformInterpolationTable.C:36-42).");
    }
    if (table.dx == scalar(0))
    {
        throw std::runtime_error(who + "dx is 0, an interval OpenFOAM divides by.");
    }
}

// Each wall function patch's own Cmu, kappa, E and omega beta1 (omegaWallFunctionFvPatchScalarField.C:191-193, :408;
// epsilonWallFunctionFvPatchScalarField.C:192-195); other patches the omega defaults or the model's epsilon ones
inline void wallFunctionPatchCoeffs(
    const std::vector<FvPatch>& fvp,
    const FieldData<scalar>& sFD,
    const GeometricField<scalar>& s,
    const std::string& secondName,
    const KEpsilonCoeffs& ke,
    std::vector<scalar>& cmu,
    std::vector<scalar>& kappa,
    std::vector<scalar>& E,
    std::vector<scalar>& beta1)
{
    cmu.clear();
    kappa.clear();
    E.clear();
    beta1.clear();
    const bool omega = secondName == "omega";
    if (!omega && secondName != "epsilon")
    {
        return;
    }
    const WallFunctionCoeffs def;
    cmu.assign(fvp.size(), omega ? def.Cmu : ke.CmuWall);
    kappa.assign(fvp.size(), omega ? def.kappa : ke.kappa);
    E.assign(fvp.size(), omega ? def.E : ke.E);
    if (omega)
    {
        beta1.assign(fvp.size(), def.beta1);
    }
    for (std::size_t pi = 0; pi < fvp.size(); ++pi)
    {
        const auto* pb = findPatchEntry(sFD.boundary, fvp[pi]);
        const bool own = pb && (omega ? (pb->type == "omegaWallFunction" || pb->type == "atmOmegaWallFunction")
                                      : (pb->type == "epsilonWallFunction" || pb->type == "atmEpsilonWallFunction"));
        if (!own)
        {
            continue;
        }
        const WallFunctionCoeffs& wc = s.boundary[pi]->wallCoeffs();
        cmu[pi] = wc.Cmu;
        kappa[pi] = wc.kappa;
        E[pi] = wc.E;
        if (omega)
        {
            beta1[pi] = wc.beta1;
        }
    }
}

// The turbulence start fields, read from fieldDir with the nut wall function + turbulent-inlet BCs applied.
struct TurbulenceFields { GeometricField<scalar> k, eps, nut, ReThetat, gammaInt;     TurbulentInletMasks turbInletMasks;
};

inline TurbulenceFields readTurbulenceFields(const std::string& fieldDir, const std::vector<FvPatch>& fvp, label nC,
                                             DeviceSimpleControls& ctl, const std::string& secondName,
                                             const GeometricField<vector>& U,
                                             // Non-null: the calling driver does NOT maintain per-step
                                             // boundaries on these fields, so refuse them by that name
                                             // (frozen_bc_guard.cuh). gpuPimpleFoam maintains fixedMean
                                             // on k/epsilon/omega/nuTilda/nut and passes null.
                                             const char* frozenGuardDriver = nullptr,
                                             bool frozenGuardCodedMaintained = false,
                                             // copiedFixedValue on k from nut: kept where the driver's DeviceSimpleSolver
                                             // makes the copy at k's updateCoeffs (updateCopiedK)
                                             bool copiedKMaintained = false,
                                             // `useImplicit true` (refuseUseImplicit) is checked under this name where
                                             // frozenGuardDriver is null: gpuPimpleFoam's, which read it past before
                                             const char* useImplicitDriver = nullptr)
{
    auto guardFrozen = [&](const FieldData<scalar>& fd, const std::string& nm)
    {
        if (frozenGuardDriver)
        {
            // a coded condition is maintained on k, nuTilda and epsilon|omega only: setupCodedBCs registers no nut
            // (coded_bc_setup.cuh), so one there would hold its file `value`
            refuseFrozenPerStepBC(fd, nm, frozenGuardDriver, frozenGuardCodedMaintained && nm != "nut");
        }
        // k, epsilon, omega, nuTilda: each is its own model's solved matrix (kOmegaSSTBase.C:593, :618; kEpsilon.C:268,
        // :288; SpalartAllmarasBase.C:485), where OpenFOAM stops on a patch's flag; nut never is. MEASURED (Arrhenius
        // 6892426): kqRWallFunction, epsilonWallFunction, omegaWallFunction and a k inlet with the flag stopped
        // OpenFOAM's simpleFoam, pimpleFoam and rhoSimpleFoam, "Not implemented" (polyPatch.H:352); nutkWallFunction
        // with it moved nothing (0). pimpleFoam ran all three to the end (1.7e-11 from OpenFOAM without the flag)
        const char* const useImplicitWho = frozenGuardDriver ? frozenGuardDriver : useImplicitDriver;
        if (useImplicitWho)
        {
            refuseUseImplicit(fd, nm, useImplicitWho, nullptr,
                              nm == "nut" ? "nut is assigned by the model's correctNut, never solved" : nullptr);
        }
        // no driver that reads its turbulence fields here evaluates an `expression` uniformValue
        refuseFrozenExpressionBC(fd, nm, frozenGuardDriver ? frozenGuardDriver : "this solver's device path");
    };
    TurbulentInletMasks masks;
    // EVERY WALL FUNCTION'S OWN Cmu, kappa and E are applied per patch on this path, as OpenFOAM applies them:
    // epsilon's and omega's per wall face (fillEpsilonWallCoeffs), nut's per boundary face (DeviceSimpleSolver's
    // NutWallFaceCoeffs), kLowRe's, nutkRough's and alphatJayatilleke's per patch, and the velocity laws' (nutURough, atmNut,
    // atmNutU) as one law for every wall with two different ones refused by name (selectNutWall). So the reader no longer
    // announces them as unhonoured
    if (ctl.turbulent)
    {
        brae::perPatchWallCoeffsHonoured() = true;
    }
        // Wall-function fidelity guard -- fail loud on a nut/epsilon/omega wall-function BC placed on a patch NOT typed
        // 'wall': brae gates the near-wall model on the geometric patch type, so the wall function would be SILENTLY
        // inert. The entry resolves to its patches through the SAME machinery buildField uses
        // (patchesResolvingTo: exact name, group, regex, last pattern wins), so a regex-keyed wall
        // function -- `"(upperWall|lowerWall)"` is how backwardFacingStep2D writes every one of its wall
        // BCs -- is checked like a concrete one. It used to be compared by exact name and silently
        // skipped (audit finding #16), which disarmed this guard on exactly the cases that use it most.
        // An entry that resolves to NO patch is dead text and stays skipped, as OpenFOAM ignores it.
        // NOTE: nutUSpalding/nutUBlended on a non-SA model are NO LONGER an
        // error -- brae now honours the velocity-based nut wall function on any RAS model (see setNutWall + the
        // NutWall dispatch in device_simple_foam.cuh), matching OpenFOAM.
        auto guardWallFn = [&](const FieldData<scalar>& fd, const std::string& field) {
            auto isWF = [](const std::string& t) {
                return t == "nutkWallFunction" || t == "nutUSpaldingWallFunction" || t == "nutLowReWallFunction"
                    || t == "nutUBlendedWallFunction" || t == "atmNutkWallFunction" || t == "epsilonWallFunction" || t == "omegaWallFunction"
                    || t == "nutkRoughWallFunction" || t == "atmEpsilonWallFunction" || t == "atmOmegaWallFunction"
                    || t == "kLowReWallFunction";
            };
            for (const auto& pb : fd.boundary)
            {
                if (!isWF(pb.type)) continue;
                for (const FvPatch* q : patchesResolvingTo(fd.boundary, pb, fvp))
                    if (q->type != "wall")
                        throw std::runtime_error(field + " boundaryField key '" + pb.name + "' (" + pb.type
                            + ") resolves to patch '" + q->name + "', which is type '" + q->type + "' (not"
                            " 'wall'). brae applies the near-wall model only on 'wall' patches, so"
                            " it would be SILENTLY inert (no wall shear / near-wall constraint). Retype the patch as 'wall'"
                            " in constant/polyMesh/boundary.");
            }
        };
        // nut on a patch that is not a wall takes what correctNut's nut_.correctBoundaryConditions() evaluates there, by that
        // patch's own type (DeviceSimpleSolver::nonWallNutPatches: calculated, fixedValue, the cell's value, the inletOutlet
        // family's switch). Any other type is refused by name: under a velocity-based wall function every non-wall face kept
        // the value the file gave it, which no type but fixedValue does in OpenFOAM
        auto guardNonWallNut = [&](const FieldData<scalar>& fd) {
            auto carried = [](const std::string& t) {
                return t == "calculated" || t == "fixedValue" || t == "zeroGradient" || t == "slip" || t == "symmetry"
                    || t == "symmetryPlane" || t == "wedge" || t == "empty" || t == "inletOutlet" || t == "freestream"
                    || t == "outletInlet" || t == "extrapolatedCalculated";
            };
            // ...which includes a `wall` patch whose nut condition is not a wall function (ctl.nutWallFnPatch): its faces are
            // evaluated the same way
            ctl.nutWallFnPatch.assign(fvp.size(), 0);
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                const auto* e = findPatchEntry(fd.boundary, fvp[pi]);
                if (fvp[pi].type == "wall" && e && isNutWallFnType(e->type))
                {
                    ctl.nutWallFnPatch[pi] = 1;
                }
            }
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                const FvPatch& q = fvp[pi];
                if (ctl.nutWallFnPatch[pi] || isCoupledInterfaceType(q.type)) continue;
                const auto* e = findPatchEntry(fd.boundary, q);
                if (e && !carried(e->type))
                    throw std::runtime_error(
                        "brae: patch '" + q.name + "' resolves its nut BC to key '" + e->name + "' of type '" + e->type
                        + "', which this driver does not evaluate on a patch without a nut wall function (it carries calculated, "
                        "fixedValue, zeroGradient, slip, symmetry, symmetryPlane, wedge, empty, inletOutlet, freestream, "
                        "outletInlet and extrapolatedCalculated there). Refusing rather than keeping the file's value.");
            }
        };
        // Pick the nut wall function from the 0/nut wall-patch BC TYPE (OpenFOAM does this per-BC, not by model):
        // nutUSpalding -> Spalding, nutUBlended -> Blended, else nutk. Warn once on nutLowRe (mapped to nutk: identical
        // only on a resolved y+<yPlusLam mesh). SA keeps its Spalding path regardless (ctl.sa short-circuits below).
        // The nut wall-function family, in one place so the refusal below and guardWallFn cannot drift.
        auto isNutWallFn = [](const std::string& t) { return isNutWallFnType(t); };
        auto setNutWall = [&](const FieldData<scalar>& fd) {
            selectNutWall(fd, fvp, ctl.sa, ctl.modelName, ctl.nutWall, ctl.atmNutk, &ctl.nutLaw, &ctl.nutTableName,
                          &ctl.nutBlend);
            if (ctl.nutWall == NutWall::Tabulated)
            {
                // constant/ beside the start time's directory: fieldDir is <case>/<startTime>
                const std::string caseDir = fieldDir.substr(0, fieldDir.find_last_of('/'));
                readUPlusTable(caseDir + "/constant/" + ctl.nutTableName, ctl.nutTableName, ctl.nutTable, ctl.nutTableData);
            }
        };
        GeometricField<scalar> k, eps, nut, ReThetat, gammaInt;   // ReThetat/gammaInt: kOmegaSSTLM transition
        if (ctl.les)   // pure LES Smagorinsky: ONLY nut (algebraic sub-grid viscosity); no k/epsilon/omega/nuTilda transport.
        {
            const FieldData<scalar> nutFD = readField<scalar>(fieldDir + "/nut");
            guardFrozen(nutFD, "nut");
            guardWallFn(nutFD, "nut");
            // The algebraic-LES device path honours EXACTLY ONE nut wall function -- nutUSpalding
            // (device_simple_foam.cu, ctl_.nutWall == NutWall::Spalding on the ctl_.les arm); every
            // other selection falls to plain cell-value extrapolation there, while setNutWall printed
            // the case's function as honoured -- the audit's finding #14: an LES case with
            // nutkWallFunction ran with no wall model at all and the log said otherwise. The k-based
            // family is not portable here either way -- algebraic LES carries no k field, and OpenFOAM
            // feeds those functions the model's own sgs k() estimate. BEFORE setNutWall, so the refused
            // run never prints a wall function as honoured.
            for (const auto& pb : nutFD.boundary)
            {
                if (isNutWallFn(pb.type) && pb.type != "nutUSpaldingWallFunction")
                    throw std::runtime_error(
                        "brae: 0/nut patch '" + pb.name + "' asks for " + pb.type + " on LESModel "
                        + ctl.modelName + ". The algebraic-LES path honours only "
                        "nutUSpaldingWallFunction (velocity-based); any other wall function would run "
                        "as plain extrapolation under the case's name. Refusing rather than running "
                        "without the wall model the case asked for.");
            }
            // Which walls carry a nut wall function, and each other patch's nut by its type, as the RAS and SA readers do.
            // Not called here before, so ctl.nutWallFnPatch stayed empty and every `wall` counted as a wall-function patch: a
            // wall whose nut is `calculated` took the cells' nut where OpenFOAM's correctNut leaves Ck*delta_b*sqrt(k_b), ~1e-35
            // (LESdelta's boundary is SMALL), 2.5e-01 off OpenFOAM on LES/vortexShed's cylinder under Smagorinsky (Arrhenius
            // 5904212). CONTROL BRAE_CONTROL_WALL_NUT_BY_PATCH_TYPE=1 (device_simple_foam.cu, nutWallPatch).
            guardNonWallNut(nutFD);
            setNutWall(nutFD);   // honour a velocity-based nut wall function (nutUSpaldingWallFunction) if the case uses one
            nut = buildField<scalar>(nutFD, fvp, nC);
            nut.evaluateBoundary();
        }
        else if (ctl.sa)   // Spalart-Allmaras (one-equation): nuTilda -> the "k" slot, nut. BCs (freestream + fixedValue-0 wall) need no inlet calc.
        {
            k   = buildField<scalar>(readField<scalar>(fieldDir + "/nuTilda"), fvp, nC);
            k.evaluateBoundary();
            const FieldData<scalar> nutFD = readField<scalar>(fieldDir + "/nut");
            guardFrozen(nutFD, "nut");
            guardWallFn(nutFD, "nut");
            guardNonWallNut(nutFD);
            // The SA device path used to hard-force Spalding (`ctl_.sa || ...` in device_simple_foam.cu)
            // whatever 0/nut asked for -- the audit's finding #15. bump2D:SpalartAllmaras ships
            // nutLowReWallFunction, whose calcNut() returns Zero UNCONDITIONALLY on every model
            // (nutLowReWallFunctionFvPatchScalarField.C:38-42), and got a Newton uTau instead. The BC
            // selects now: Spalding and LowRe are honoured; the k-based family refuses -- OpenFOAM
            // feeds it SpalartAllmarasBase::k(), the derived estimate
            // cbrt(fv1)*nuTilda*sqrt(2/Cmu)*|symm(grad U)| (SpalartAllmarasBase.C:394-405), which brae
            // does not carry; and a concrete wall patch whose nut names NO wall function refuses too,
            // because the device writes the selected function on every wall face and has no
            // evaluate-the-BC path to spare it. A case where no wall-typed patch names any nut wall
            // function keeps the Spalding arithmetic every existing SA gate was measured on.
            std::string saWallFn;
            for (const auto& pb : nutFD.boundary)
            {
                if (isNutWallFn(pb.type))
                {
                    if (pb.type != "nutUSpaldingWallFunction" && pb.type != "nutLowReWallFunction")
                        throw std::runtime_error(
                            "brae: 0/nut patch '" + pb.name + "' asks for " + pb.type + " on "
                            "SpalartAllmaras. The SA path honours nutUSpaldingWallFunction (Newton "
                            "uTau) and nutLowReWallFunction (zero); OpenFOAM computes the k-based "
                            "family from the model's derived k() estimate, which brae does not carry. "
                            "Refusing rather than running Spalding under the case's name.");
                    if (!saWallFn.empty() && saWallFn != pb.type)
                        throw std::runtime_error(
                            "brae: 0/nut carries both '" + saWallFn + "' and '" + pb.type + "' on "
                            "SpalartAllmaras. This driver applies ONE wall function to every wall; "
                            "OpenFOAM dispatches per patch and honours both. Refusing rather than "
                            "silently picking one.");
                    saWallFn = pb.type;
                }
            }
            // A wall patch whose nut condition is not a wall function was refused here ("the SA path writes its wall
            // function on every wall face"). It no longer does: the wall function is written on the patches whose nut
            // condition is one (ctl.nutWallFnPatch, set by guardNonWallNut above, which also refuses any type it does not
            // evaluate), and every other wall's nut takes its own condition, as OpenFOAM's correctNut does. A low-Re wall,
            // nut and nuTilda fixedValue 0 beside a nutUSpaldingWallFunction wall on pimpleFoam/RAS/pitzDaily: brae could
            // not run it. A wall patch with NO entry at all is left to buildField's own fatal.
            ctl.nutWall = (saWallFn == "nutLowReWallFunction") ? NutWall::LowRe : NutWall::Spalding;
            std::printf("  nut wall function: %s (honoured on %s per the BC)\n",
                        saWallFn.empty() ? "none (no wall's nut condition names one; each wall takes its own)"
                                         : saWallFn.c_str(),
                        ctl.modelName.c_str());
            nut = buildField<scalar>(nutFD, fvp, nC);
            nut.evaluateBoundary();
        }
        else if (ctl.turbulent)
        {
            const FieldData<scalar> kFD = readField<scalar>(fieldDir + "/k");
            guardFrozen(kFD, "k");
            // epsilon's wall functions take their own patch's Cmu, kappa and E (ctl.epsWall* below), so the reader does
            // not announce those as unhonoured
            if (secondName == "epsilon")
            {
                brae::epsilonWallCoeffsHonoured() = true;
            }
            const FieldData<scalar> sFD = readField<scalar>(fieldDir + "/" + secondName);
            guardFrozen(sFD, secondName);
            {
                GenericUpdateScope carried(copiedKMaintained ? unsigned(carriesCopiedFixedValue) : 0u);
                k = buildField<scalar>(kFD, fvp, nC);
            }
            k.evaluateBoundary();
            eps = buildField<scalar>(sFD, fvp, nC);
            eps.evaluateBoundary();
            const FieldData<scalar> nutFD = readField<scalar>(fieldDir + "/nut");
            guardFrozen(nutFD, "nut");
            guardWallFn(nutFD, "nut");
            guardNonWallNut(nutFD);
            guardWallFn(sFD, secondName);
            guardWallFn(kFD, "k");   // kLowReWallFunction, whose y is the wall distance of a wall patch
            setNutWall(nutFD);   // honour the BC-specified velocity-based nut wall function (nutUSpalding/nutUBlended)
            // WHICH PATCHES THE TURBULENCE WALL FUNCTION ACTUALLY APPLIES TO. OpenFOAM's
            // epsilonWallFunction/omegaWallFunction are BC objects on this field: only a patch whose BC
            // is one of them gets an epsilon0/G0 override. brae built its wall set from the patch TYPE,
            // so a `wall`-typed patch carrying a plain BC was overridden too.
            //
            // turbulentFlatPlate's `topWall` is exactly that -- typed `wall`, but U slip, k and epsilon
            // zeroGradient, nut calculated, i.e. a slip far-field. brae pinned epsilon in its 545
            // adjacent cells to the wall-function value 1.556e-03 where OpenFOAM transports it to
            // 3.055e-02, so nut came out 1028x high, the freestream k never decayed from its 1.08e-03
            // inlet value (OpenFOAM's decays to 1.55e-04) and the run diverged at iteration 395.
            // findPatchEntry, NOT a name comparison: a boundaryField key may be an exact name, a GROUP or
            // a REGEX, and OpenFOAM resolves it in that order with the last match winning.
            // backwardFacingStep2D writes its wall BC as "(upperWall|lowerWall)", so comparing names
            // matched nothing, left this mask all zeros, and removed the wall function from the whole
            // case -- U went to 1.400e-01 against OpenFOAM and omega to 9.905e-01 before the suite
            // caught it.
            ctl.turbWallPatch.assign(fvp.size(), 0);
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                const auto* pb = findPatchEntry(sFD.boundary, fvp[pi]);
                if (pb && (pb->type == "epsilonWallFunction" || pb->type == "omegaWallFunction"
                           || pb->type == "atmEpsilonWallFunction" || pb->type == "atmOmegaWallFunction"))
                    ctl.turbWallPatch[pi] = 1;
            }
            // atmEpsilonWallFunction / atmOmegaWallFunction: each patch's z0, for the wall treatment's roughness length
            // (DeviceWallData::wfAtmZ0). They derive from epsilonWallFunction / omegaWallFunction, so the patch is one of
            // the wall-function patches above, and OpenFOAM applies them to wall-type patches only as it does the base
            // classes (a non-wall patch is refused by guardWallFn)
            ctl.atmWallZ0.clear();
            ctl.atmWallZ0Time.clear();
            for (std::size_t pi = 0; pi < fvp.size(); ++pi)
            {
                const std::vector<scalar>* z0 = eps.boundary[pi]->atmWallZ0();
                if (!z0)
                {
                    continue;
                }
                if (const Function1* z0t = eps.boundary[pi]->atmZ0Time())
                {
                    ctl.atmWallZ0Time.emplace_back(pi, *z0t);
                }
                if (ctl.atmWallZ0.empty())
                {
                    ctl.atmWallZ0.assign(fvp.size(), std::vector<scalar>{});
                }
                ctl.atmWallZ0[pi] = *z0;
            }
            // each epsilonWallFunction patch's own coefficients (the built patch field carries what its dictionary
            // wrote, defaults 0.09, 0.41, 9.8): turbineSiting's terrain writes `kappa 0.4`, which the model-wide 0.41
            // replaced -- epsilon 2.4e-02 from OpenFOAM in every terrain cell at iteration 1 (Arrhenius, 2026-12-07)
            // ...and each omegaWallFunction / atmOmegaWallFunction patch's own Cmu, kappa, E and beta1 (omegaWallFunction
            // FvPatchScalarField.C:191-193, :408; atmOmegaWallFunctionFvPatchScalarField.C:58-60 through that base): the omega
            // kernel took the model's (kappa and E from kOmegaSSTCoeffs, which OpenFOAM never reads there, Cmu 0.09, the
            // model's beta1) on every wall, announced for the three and silent for beta1. See tests/bc_rows/rows_wfcoeff.py
            wallFunctionPatchCoeffs(fvp, sFD, eps, secondName, ctl.keCoeffs, ctl.epsWallCmu, ctl.epsWallKappa, ctl.epsWallE,
                                    ctl.omegaWallBeta1);
            // each patch's epsilon (omega) condition's blender and lowReCorrection, per patch (fillWallBlend): the factory
            // resolved the blender (resolveWallBlender)
            ctl.turbWallOmega = (secondName == "omega");
            ctl.turbWallBlend.assign(fvp.size(), WallBlender{});
            ctl.turbWallLowRe.assign(fvp.size(), 0);
            for (std::size_t pi = 0; pi < fvp.size() && pi < eps.boundary.size(); ++pi)
            {
                const WallFunctionCoeffs& wc = eps.boundary[pi]->wallCoeffs();
                ctl.turbWallBlend[pi] = WallBlender{wc.blend, wc.blendN};
                // lowReCorrection: epsilonWallFunction's, and atmEpsilonWallFunction's through it
                // (epsilonWallFunctionFvPatchScalarField.C:414)
                const bool epsWf = !ctl.turbWallOmega && eps.boundary[pi]->isTurbulenceWallFunction();
                ctl.turbWallLowRe[pi] = (epsWf && wc.lowRe > 0) ? 1 : 0;
            }
            {
                std::size_t nWF = 0, nWall = 0;
                for (std::size_t pi = 0; pi < fvp.size(); ++pi)
                {
                    if (fvp[pi].type != "wall") continue;
                    ++nWall;
                    if (ctl.turbWallPatch[pi]) ++nWF;
                }
                if (nWF != nWall)
                    std::printf("  turbulence wall function on %zu of %zu wall patch(es) -- the rest carry a "
                                "plain %s BC and are NOT overridden, as in OpenFOAM\n", nWF, nWall, secondName.c_str());
            }
            // epsilonWallFunction `lowReCorrection`, off the epsilon BC that names it. It was read by
            // NOTHING before: the entry sits inside a boundaryField patch dictionary, which the dict audit
            // does not track per key, so a case asking for it got the high-Re log-law epsilon and no
            // warning. turbulentFlatPlate:kEpsilon at y+ ~ 1 diverged at iteration 10 on that.
            for (const auto& pb : sFD.boundary)
            {
                // atmEpsilonWallFunction reads the same switch (its base's lowReCorrection_, atmEpsilonWallFunction
                // FvPatchScalarField.C:106)
                if ((pb.type == "epsilonWallFunction" || pb.type == "atmEpsilonWallFunction") && pb.epsLowRe)
                {
                    ctl.keCoeffs.epsLowRe = true;
                    std::printf("  epsilonWallFunction: lowReCorrection ON (resolved faces take "
                                "eps = 2*k*nu/y^2 and contribute no wall production)\n");
                    break;
                }
            }
            nut = buildField<scalar>(nutFD, fvp, nC);
            nut.evaluateBoundary();
            if (ctl.lm)   // kOmegaSSTLM transition fields
            {
                ReThetat = buildField<scalar>(readField<scalar>(fieldDir + "/ReThetat"), fvp, nC);
                ReThetat.evaluateBoundary();
                gammaInt = buildField<scalar>(readField<scalar>(fieldDir + "/gammaInt"), fvp, nC);
                gammaInt.evaluateBoundary();
                std::printf("  kOmegaSSTLM (Langtry-Menter transition): + ReThetat + gammaInt transport\n");
            }
            // turbulent-inlet BCs are NOT evaluated here. OF's rule is that a boundary condition updates
            // when ITS OWN equation is assembled: turbulentIntensityKineticEnergyInlet and
            // turbulentMixingLengthDissipationRateInlet are k/epsilon BCs, so their updateCoeffs() first
            // fires inside kEqn/epsEqn (kEpsilon.C:252,273) -- called from turbulence->correct(), the LAST
            // phase of the outer iteration. Until then the patch simply holds the `value` entry read from
            // the file, exactly like any other fixedValue-derived BC at construction.
            //
            // Evaluating them here instead made the FIRST momentum solve see an inlet k recomputed from
            // the set-up velocity. On squareBend that is k = 1.5*(0.05*523.087)^2 = 1026 against the
            // file's `uniform 1`, so the inlet `calculated` nut (Cmu*k_b^2/eps_b) came out 0.0877 instead
            // of 0.09*1/200 = 4.5e-04 -- and the inlet boundary diffusivity 157x OF's, which propagated
            // through Upred, HbyA, phiHbyA, phid and p.
            //
            // A3 fixed these inlets being FROZEN at set-up and never refreshed. The refresh is right; doing
            // it a phase early is not. Only the per-face MASKS are built here -- they say WHICH faces
            // correctTurbulence() must recompute, which is set-up information, not a value.
            masks = buildTurbulentInletMasks(kFD, sFD, fvp);
        }
    return { std::move(k), std::move(eps), std::move(nut), std::move(ReThetat), std::move(gammaInt), std::move(masks) };
}

}  // namespace brae
