#pragma once
// Reads an OpenFOAM field file: dimensions / internalField (uniform|nonuniform) /
// boundaryField { patch { type; value; ... } }. Templated on the value type (scalar/vector).
// ASCII AND BINARY. This line used to say "ASCII for now; binary field values land with the binary
// field reader (later increment)" and had said so since the init commit, two weeks after the binary
// reader landed -- long enough for an audit of this port to read it and conclude, wrongly, that brae
// could not restart from an OpenFOAM binary write. Every read here goes through TokenStream, whose
// readWhole transcodes a binary buffer first (foam_token_reader.cu:170-175, foamBinaryToAscii at :75).
// Measured: brae restarting from OpenFOAM's own binary time directory writes values IDENTICAL to the
// same restart from a 17-digit ascii conversion of it.
// NOT YET honoured on that path: the file's `arch "LSB;label=32;scalar=64"` header. foamBinaryToAscii
// hardcodes 4-byte labels and 8-byte scalars, so a file from an OpenFOAM built WM_LABEL_SIZE=64 or
// WM_PRECISION_OPTION=SP decodes at the wrong stride -- see the note there.
#include "cf_types.cuh"
#include "function1.cuh"   // OF Function1: constant / table
#include "function1_new.cuh"   // every other Function1 form, read from the patch dictionary (resolveFunction1Forms)
#include "patchExprFunction1.cuh"   // OF PatchFunction1 `expression`: the spec the reader fills
#include "foam_token_reader.cuh"
#include "foam_dict.cuh"   // dictControl, compileFoamRegex
#include "brae_notice.cuh"   // noticeApproximated: a per-patch wall-function coefficient brae applies model-wide
#include "case_order.cuh"   // BRAE_RENUMBER: a field's values into the run's cell order as they are read
#include <algorithm>
#include <regex>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>
#include <filesystem>
#include <map>
#include <set>
#include <memory>
#include <utility>

namespace brae {

// Foam::Switch on a TOKEN, the boundaryField form. FoamDict::switchOr does this for a dictionary entry;
// the patch dictionaries here are read straight off a TokenStream, so they need the same table.
// Switch.C:92-137: `false no off none 0 f n` and `true yes on any 1 t y`, and anything else is
// OpenFOAM's `Unknown switch <str>` FatalError -- NOT false. Five patch switches in this file tested
// `{true,yes,on,1}` and read every other word, including OpenFOAM's own `any`, `t` and `y`, as FALSE:
// each of those silently runs a BC feature the case switched ON.
inline bool ofSwitchToken(
    const std::string& v,
    const char*        key)
{
    return FoamDict::switchWord(v, key);
}
// ...the token just read off `ts`, which stops OpenFOAM if it was a quoted string (Switch.C:227-246)
inline bool ofSwitchToken(
    const TokenStream& ts,
    const std::string& v,
    const char*        key)
{
    return FoamDict::switchAt(v, key, ts.position() > 0 && ts.quotedAt(ts.position() - 1),
                              ts.position() > 0 ? ts.signAt(ts.position() - 1) : 0);
}

template <typename T> inline T readFoamValue(TokenStream& ts);
template <> inline scalar readFoamValue<scalar>(TokenStream& ts) { return ts.nextScalar(); }
template <> inline vector readFoamValue<vector>(TokenStream& ts)
{
    ts.expect("(");
    vector v{ts.nextScalar(), ts.nextScalar(), ts.nextScalar()};
    ts.expect(")");
    return v;
}
// OF SymmTensor's I/O order, which is also its component order: (xx xy xz yy yz zz).
template <> inline symmTensor readFoamValue<symmTensor>(TokenStream& ts)
{
    ts.expect("(");
    symmTensor t{ts.nextScalar(), ts.nextScalar(), ts.nextScalar(),
                 ts.nextScalar(), ts.nextScalar(), ts.nextScalar()};
    ts.expect(")");
    return t;
}

// Skip an unhandled dict entry's tokens up to (not including) its terminating ';', paren-aware so nested "(...)" lists
// / tables / Function1 entries are consumed whole. initialDepth accounts for a leading '(' the caller already read.
// Leaves the ';' in place for the caller's ts.expect(";"). Single source for the reader's 3 table/skip fallbacks.
// Skip an entry's VALUE. Returns true if it consumed a sub-dictionary (which has no trailing ';', so the
// caller must not expect one) and false for an ordinary value terminated by ';'.
//
// Brace tracking is not decoration. A patch entry can carry a sub-DICTIONARY value -- fanPressure's
//     fanCurve { type table; file "<constant>/FluxVsdP.dat"; }
// is one -- and a paren-only scan stops at the ';' INSIDE that block. The block's own '}' is then taken
// for the patch's, and every later patch of the field is swallowed: the failure surfaced as "no
// boundaryField entry for patch outlet1" on pimpleFoam/RAS/TJunctionFan, naming a patch that is plainly
// there and pointing nowhere near the fanCurve two entries above it. The polyMesh boundary parser had the
// identical bug for cyclicACMI's `scaleCoeffs` block.
inline bool skipToSemicolon(TokenStream& ts, int initialDepth = 0)
{
    if (initialDepth == 0 && ts.peek() == "{")   // sub-dictionary value: skip it balanced, no ';' follows
    {
        ts.expect("{");
        for (int d = 1; d > 0; )
        {
            const std::string t = ts.next();
            if      (t == "{") ++d;
            else if (t == "}") --d;
        }
        return true;
    }
    int depth = initialDepth;
    while (!(depth == 0 && ts.peek() == ";"))
    {
        const std::string s = ts.next();
        if (s == "(") ++depth;
        else if (s == ")") --depth;
    }
    return false;
}

// outletMappedUniformInlet's history on one outlet (outletMappedUniformInletFvPatchField.H: mapTimes_[i], mapFields_[i]):
// the (time, value) pairs updateCoeffs appends and consumes (.C:326-334, 378-401) and write() writes (.C:447-454). The
// state outlives the field object brae builds from a file, so it lives here, one per process under its patch and outlet
// name: the factory seeds it from the file's mapField and mapTime, the solver's update advances it
// (mapped::outletMappedDelayed) and the writer writes it
struct OutletMapHistory
{
    std::vector<scalar> time;
    std::vector<vector> field;
};
inline std::map<std::string, OutletMapHistory>& outletMapHistories()
{
    static std::map<std::string, OutletMapHistory> histories;
    return histories;
}
inline std::string outletMapKey(
    const std::string& patch,
    const std::string& outlet)
{
    return patch + "/" + outlet;
}

template <typename T>
struct PatchFieldData
{
    std::string    name;
    std::string    type;
    // the keyword was written quoted, so OpenFOAM reads it as a pattern (entryIO.C:57-68): findPatchEntry's passes
    bool           pattern = false;
    bool           hasValue     = false;
    // kLowReWallFunction's own entries, OpenFOAM's defaults when absent (kLowReWallFunctionFvPatchScalarField.C:91-102)
    scalar         kLowReCeps2 = scalar(1.9);
    scalar         kLowReCk = scalar(-0.416);
    scalar         kLowReBk = scalar(8.366);
    scalar         kLowReC = scalar(11.0);
    // nutTabulatedWallFunction's uPlusTable, the name of a uniformInterpolationTable in constant/ (MUST_READ word,
    // nutUTabulatedWallFunctionFvPatchScalarField.C:149)
    std::string    uPlusTable;
    // uniformFixedValue whose uniformValue is a Function1 (table / polynomial / coded / expression)
    // rather than a constant. brae cannot evaluate those, and the danger is that the entry ALSO carries a
    // stale `value` from an overridden fixedValue entry, so the field silently takes that constant
    // instead. Recorded here and refused at construction rather than guessed at.
    std::string    unsupportedFunction1;
    // uniformFixedValue whose uniformValue is `{ type expression; ... }` (OF PatchFunction1Types::
    // PatchExprField): the expression, its variables and its functions<> dictionaries, evaluated per
    // face at every updateCoeffs by patchExprFunction1.cuh. Distinct from unsupportedFunction1, which
    // stays the refusal for every other non-constant form.
    PatchExprSpec  patchExpr;
    bool           hasPatchExpr = false;
    Function1      p0Function1;              // uniformTotalPressure p0(t); empty unless hasP0Function1
    bool           hasP0Function1 = false;
    // uniformFixedValue's scalar `uniformValue table ((t v) ...)`, kept for a driver that evaluates it at every
    // updateCoeffs (uniformFixedValueFvPatchField.C:171-182) and for the writer to echo. unsupportedFunction1 stays
    // "table" beside it, so the factory still refuses it on every driver that does not claim it.
    Function1      uniformValueTable;
    bool           hasUniformValueTable = false;
    // a Function1 table's outOfBounds and interpolationScheme (the words, "" where absent), where TableBase reads them:
    // the coefficients the table is built on, <key>Coeffs when the patch has that dictionary, else the patch dictionary
    // itself (Function1New.C:121-132, TableBase.C:69-86). Key "" holds the patch's own; applyTableKeys hands them to
    // every table of the patch once it is read
    std::map<std::string, std::pair<std::string, std::string>> tableKeyWords;
    std::set<std::string> tableCoeffsSeen;
    // pressureInletOutletVelocity's optional `tangentialVelocity`, read as OpenFOAM reads it:
    // vectorField("tangentialVelocity", dict, p.size()) (pressureInletOutletVelocityFvPatchVectorField.C:90),
    // `uniform`, `nonuniform` or `$internalField`. OpenFOAM turns it into refValue = tv - n*(n & tv) once,
    // at construction (:130-136). The shared factory builds it for a driver that carries the directionMixed
    // refValue (carriesRotatingPiov) and refuses it on every other; interFoam claims it before the factory
    // (claimTangentialVelocity).
    bool           hasTangentialVelocity = false;
    // freestream's `freestreamBC` sub-dictionary: the condition OpenFOAM builds in place of freestreamValue when that is
    // absent (freestreamFvPatchField.C:59-82, fvPatchField::New on the patch with dict.subDict("freestreamBC")) and
    // evaluates at every updateCoeffs (:174-181). Read as a patch entry of its own on the same patch (readPatchEntry), so
    // the factory builds it as it builds any condition. With freestreamValue present OpenFOAM never reads it (:59-71): an
    // entry that cannot be read is kept as freestreamBCError and refused only where the free stream comes from it
    bool           hasFreestreamBC = false;
    std::shared_ptr<PatchFieldData<T>> freestreamBC;
    std::string    freestreamBCError;
    // the sub-dictionary of the patch's entry this entry is ("freestreamBC" for the one above), empty for a patch's own
    // entry: what echoes the entry's inputs from sourcePath reads boundaryField/<name>/<subDictKey>
    std::string    subDictKey;
    bool           tvUniform = false;
    T              tvUniformValue{};
    std::vector<T> tvValues;
    // the entry was there and NOT parsed: written in the bare `(a b c)` form, or before `type`, or on a
    // patch that is not pressureInletOutletVelocity -- see the reader branch and the claim
    bool           tvBare = false;
    bool           tvUnparsed = false;
    // `patchType`: OpenFOAM keeps an entry's own type on a constraint patch whose type it names instead of
    // replacing it by the constraint (pointPatchFieldNew.C:143-161, fvPatchFieldNew.C). Recorded so the
    // readers that honour the constraint can refuse it.
    std::string    patchType;
    // the `type` as the file wrote it, before a reader or a driver rewrites `type` (empty on an entry no file wrote): what
    // fvPatchField::New checks against a constraint patch's type (geometric_field.cuh, buildField)
    std::string    fileType;
    // `useImplicit`, which fvPatchFieldBase::readDict reads for every patch field (readIfPresent<bool>,
    // fvPatchFieldBase.C:109): a coupled patch then joins its field's matrix implicitly (lduPrimitiveMeshAssembly)
    // instead of coupling through the interface. Recorded so the drivers that do not assemble it can refuse it.
    bool           useImplicit = false;
    // fixedGradient (and the heat-flux BCs derived from it): the prescribed normal gradient.
    // Plain `mixed` (Robin) carries refValue + refGradient + valueFraction. refGradient shares the
    // gradient* slots below; these two are its own. Distinct from inletValue*, which inletOutlet and the
    // freestream family use for a refValue whose blend the DEVICE recomputes each step.
    bool           hasRefValue      = false;
    bool           refValueUniform  = false;
    T              refValueUniformValue{};
    std::vector<T> refValues;
    bool           hasValueFraction = false;
    // Wall-function coefficients written ON THE PATCH. OpenFOAM's wall functions read Cmu/kappa/E from
    // the patch dictionary (wallFunctionCoefficients.C:73-78; defaults 0.09 / 0.41 / 9.8) and each patch
    // may differ; brae applies one model-wide value per closure. Parsed so a per-patch value can be
    // ANNOUNCED instead of skipped (item 16h); honouring it per patch is queued as 16h-port.
    scalar         wfCmu = 0.09, wfKappa = 0.41, wfE = 9.8;
    // omegaWallFunction's own, from the PATCH dict (omegaWallFunctionFvPatchScalarField.C:408)
    scalar         wfBeta1 = 0.075;
    bool           hasWfBeta1 = false;
    bool           hasWfCmu = false, hasWfKappa = false, hasWfE = false;
    // ...and the VISCOUS/INERTIAL SUBLAYER BLENDING those four wall functions also read from the patch
    // dictionary (wallFunctionBlenders.C:59-82: `blending`, one of stepwise/max/binomial/exponential/
    // tanh, and `n`, the binomial exponent). The default is per wall function, not global -- STEPWISE
    // for nutk/nutU/epsilon, BINOMIAL with n = 2 for omega. The factory checks and resolves both
    // (resolveWallBlender, fv_patch_field.cuh).
    std::string    wfBlending;                 // the `blending` word as written, empty when absent
    scalar         wfBlendN = 0.0;
    bool           hasWfBlendN = false;
    // nutkRoughWallFunction's roughness height and constant, per face. Both are MUST_READ scalarFields --
    // `uniform <v>` or `nonuniform List<scalar> N (...)`, anything else OpenFOAM's FatalIOError
    // (nutkRoughWallFunctionFvPatchScalarField.C:179-180, Field.C:213-268) -- and constant in time: not
    // PatchFunction1s. A form the reader cannot take is named in roughFormError and refused by the factory
    // row, which alone knows the type needs them.
    // outletPhaseMeanVelocity's target phase-mean outflow speed, MUST_READ (dict.get<scalar>("Umean"),
    // outletPhaseMeanVelocityFvPatchVectorField.C:74); its `alpha` goes to vhAlphaName
    bool           hasOpmvUmean = false;
    scalar         opmvUmean = 0;
    bool           hasRoughKs = false;
    bool           roughKsUniform = false;
    scalar         roughKsUniformValue = 0;
    std::vector<scalar> roughKsValues;
    bool           hasRoughCs = false;
    bool           roughCsUniform = false;
    scalar         roughCsUniformValue = 0;
    std::vector<scalar> roughCsValues;
    std::string    roughFormError;
    // nutURoughWallFunction's three roughness entries, each `dict.get<scalar>` (MUST_READ,
    // nutURoughWallFunctionFvPatchScalarField.C:277-279), and atmNutWallFunction's z0Min (getCheckOrDefault SMALL, >= 0,
    // atmNutWallFunctionFvPatchScalarField.C:165-172). The has* flags let the factory refuse a missing one by name.
    bool           hasRoughnessHeight = false;
    scalar         roughnessHeight = 0;
    bool           hasRoughnessConstant = false;
    scalar         roughnessConstant = 0;
    bool           hasRoughnessFactor = false;
    scalar         roughnessFactor = 0;
    bool           hasZ0Min = false;
    scalar         z0Min = 0;
    // Whether the entry named `tolerance` and `boundNut` at all: nutURoughWallFunction's tolerance defaults to 1e-4 (.C:281)
    // where nutUSpalding's is 0.01, and atmNutUWallFunction's boundNut to true (atmNutUWallFunctionFvPatchScalarField.C:152)
    // where atmNutk's is false, so the reader's one default cannot stand for both
    bool           hasNutTolerance = false;
    bool           hasAtmBoundNut = false;
    bool           vfUniform        = false;
    scalar         vfUniformValue   = 0;
    std::vector<scalar> vfValues;

    // alphaContactAngle (interFoam). theta0 in DEGREES, < 0 when the patch is not one; `limit` is the
    // word as written, because it selects between four different evaluate() bodies and defaulting it
    // would run a different one from the case's.
    scalar         contactTheta0 = -1;
    std::string    contactLimit;

    bool           hasGradient    = false;
    bool           gradientUniform = false;
    T              gradientUniformValue{};
    std::vector<T> gradientValues;
    bool           valueUniform = false;
    T              uniformValue{};
    std::vector<T> values;
    // uniformFixedValue's `uniformValue` PatchFunction1, kept in its OWN slot. It shares the `value`
    // slot above only in the sense that OF writes both and they agree; brae must write it back because
    // OF's PatchFunction1::New REQUIRES it -- an output missing it cannot be read by OpenFOAM at all.
    bool           hasUniformFn1 = false;
    T              uniformFn1Value{};
    // inletOutlet (and similar mixed BCs): the inflow value. Used as the device refValue.
    bool           hasInletValue   = false;
    bool           inletUniform    = false;
    T              inletUniformValue{};
    std::vector<T> inletValues;
    // turbulent-inlet BCs: k = 1.5*(intensity*|U|)^2; eps = Cmu^0.75 k^1.5/mixingLength; omega = sqrt(k)/(Cmu^0.25 mixingLength).
    scalar         intensity    = 0;
    // compressible::alphatWallFunction: alphat_w = rho_w*nut_w/Prt. OF's default here is 0.85
    // (alphatWallFunctionFvPatchScalarField.C: dict.getOrDefault<scalar>("Prt", 0.85)) and is NOT the
    // turbulence model's own Prt, whose default is 1.0. Two different numbers in the same case.
    scalar         Prt          = 0.85;
    // convectiveHeatTransfer's plate length, a required scalar (convectiveHeatTransferFvPatchScalarField.C:77,
    // `L_(dict.get<scalar>("L"))`); kept for the drivers that carry the condition and for the writer, which must echo it
    // (:163-168) or neither OpenFOAM nor brae restarts from the written field
    scalar         convectiveL  = 0;
    bool           hasConvectiveL = false;
    // totalPressure: OF picks its formula from these. psi "none" (the default) -> the low-speed form
    // p0 - 0.5*rho*neg(phi)*|U|^2; a NAMED psi -> the isentropic high-speed form with gamma, which brae
    // does not implement. Recorded so it can be refused by name instead of silently running low-speed.
    std::string    psiName      = "none";
    // the total-pressure family's `U`, the velocity field its dynamic head looks up (totalPressureFvPatchScalarField.C:62
    // UName_ default "U", :233 lookupPatchField(UName())); read for that family alone
    std::string    totalUName   = "U";
    bool           psiGiven     = false;   // `psi` was in the dictionary (else the type's default, set after the entry)
    bool           hasP0        = false;   // a `p0` entry, in any of its forms (totalPressure, uniformTotalPressure, fanPressure)
    scalar         gammaTP      = 1.0;
    // The key the total reference was read from -- `p0` (totalPressure) or `T0` (totalTemperature), both kept in the
    // inletValue slot -- so a writer can echo it under its own name; and waveTransmissive's (advective's) entries:
    // `field`, `fieldInf`, `lInf` (advectiveFvPatchField.C: lInf defaults to -GREAT, no relaxation); their `rho`
    // is flowRateRhoName's slot. rhoCentralFoam's nozzle boundaries (milestone H); nothing else reads them.
    std::string    totalRefKey;
    // The key the inletValue slot was read from when it is not a total reference: `inletValue` (inletOutlet),
    // `outletValue` (outletInlet) or `freestreamValue` (freestream, freestreamPressure, freestreamVelocity). OpenFOAM's
    // dictionary constructors each read their own key and refuse the others (Required entry missing), so the factory
    // checks it against the type; empty when the slot was not read from a file
    std::string    inletKey;
    // fanPressure: `direction` and the fan curve, which its write() emits beside totalPressure's entries
    // (fanPressureFvPatchScalarField.C:223-235) and pimpleFoam reads back from the start time's p (fan_pressure.cuh).
    // The curve in either spelling: `fanCurve { type table; file ...; }` as cases write it, or `fanCurve table;` +
    // `fanCurveCoeffs { file ...; }` as OpenFOAM writes it (Function1::writeData). Kept for the writer to echo.
    std::string    fanDirection;
    std::string    fanCurveType;
    std::string    fanCurveFile;
    std::vector<std::pair<scalar, scalar>> fanCurveValues;
    std::string    fanCurveOutOfBounds, fanCurveInterpolation;
    std::string    advFieldName;
    // acousticWaveTransmissive's `advectiveSpeed`, the constant speed its advectionSpeed() returns
    // (acousticWaveTransmissiveFvPatchField.C:73, `dict.get<scalar>("advectiveSpeed")`: required)
    bool           hasAdvSpeed  = false;
    scalar         advSpeed     = 0;
    // `gamma` was in the dictionary: waveTransmissive requires it (waveTransmissiveFvPatchField.C:77,
    // `dict.get<scalar>("gamma")`), where gammaTP's default 1 would stand in for the case's gas
    bool           gammaGiven   = false;
    bool           hasAdvFieldInf = false;
    scalar         advFieldInf  = 0;
    scalar         advLInf      = -1.0e300;
    // ...and `fieldInf` as the field's own Type (advectiveFvPatchField.C:105, `dict.readEntry("fieldInf", fieldInf_)`):
    // a vector field's `( x y z )`, which the scalar slot above cannot hold. Set with hasAdvFieldInf.
    T              advFieldInfT{};
    // The field file this entry was read from. A condition whose dictionary holds sub-dictionaries brae's token reader
    // does not keep (turbulentDigitalFilterInlet's `mean` and `R`) re-reads its own entry from it
    std::string    sourcePath;
    // `phi <name>;` -- the flux a flux-conditional condition looks up (totalPressure, inletOutlet,
    // pressureInletOutletVelocity and their relatives all carry a phiName_, default "phi"). It is a
    // FIELD NAME, not a number, and a solver with more than one flux can be asked for the other:
    // interFoam's solitaryGrimshaw, solitaryMcCowan and mangroveInteraction write `phi rhoPhi;` on
    // their totalPressure top. This entry was skipped with every other unknown key.
    std::string phiName = "phi";
    // flowRateInletVelocity (OF flowRateInletVelocityFvPatchVectorField). OF selects the branch by which
    // key is present: "volumetricFlowRate" -> volumetric_ = true; otherwise "massFlowRate" (default
    // rhoName "rho"). rhoInlet is only the FALLBACK used when the rho field is not registered -- in
    // rhoSimpleFoam it is, so the real patch rho is used and rhoInlet is ignored, exactly as OF does.
    bool           hasFlowRate  = false;
    bool           flowRateIsMass = false;
    // flowRateInletVelocity's `rho` entry (rhoName_, default "rho"). `rho none;` selects OpenFOAM's
    // volumetric branch even for a massFlowRate (flowRateInletVelocityFvPatchVectorField.C:205-207,
    // `volumetric_ || rhoName_ == "none"`). Unparsed, the entry was silently dropped and the mass form
    // ran: brae's inlet read 50.687834608 where OpenFOAM writes 58.85, on BOTH arms.
    std::string    flowRateRhoName = "rho";
    scalar         flowRate     = 0.0;
    // The flow rate as the Function1 OpenFOAM evaluates at every updateCoeffs (flowRate_->value(t)):
    // `constant` for the steady forms (flowRate above holds the same number), `coded` for OpenFOAM's
    // run-time-compiled one. The patch takes this, never the bare number, so a time-dependent rate
    // cannot be read as a constant by a consumer that only knows flowRate.
    Function1      flowRateFunction1;
    scalar         rhoInlet     = -1.0;   // OF default -VGREAT ("not given")
    // flowRateOutletVelocity's `rhoOutlet`, the fallback density where no rho is registered (OF default -VGREAT, "not
    // given": flowRateOutletVelocityFvPatchVectorField.C:62); its rate keys and `rho` are flowRateInletVelocity's slots
    scalar         rhoOutlet    = -1.0;
    // matchedFlowRateOutletVelocity: `inletPatch` (MUST_READ) and `volumetric` (default true)
    // (matchedFlowRateOutletVelocityFvPatchVectorField.C:59-61)
    std::string    inletPatchName;
    bool           matchedVolumetric = true;
    // variableHeightFlowRateInletVelocity: `flowRate` (a Function1) and `alpha`, the phase field's name
    // (variableHeightFlowRateInletVelocityFvPatchVectorField.C:57-58, both mandatory)
    bool           hasVhFlowRate = false;
    Function1      vhFlowRateFunction1;
    // pressureDirectedInletVelocity / pressureDirectedInletOutletVelocity: `inletDirection`, a vectorField OpenFOAM
    // reads at the patch's size (pressureDirectedInletVelocityFvPatchVectorField.C:85,
    // pressureDirectedInletOutletVelocityFvPatchVectorField.C:85). Not normalised: the velocity is
    // inletDir*phi/((n & inletDir)*magSf), so its length cancels.
    bool           hasInletDirection = false;
    bool           inletDirectionUniform = true;
    vector         inletDirectionUniformValue{0, 0, 0};
    std::vector<vector> inletDirectionValues;
    // a form the reader did not parse (a bare `(a b c)`, which Field's constructor refuses on a patch with faces,
    // Field.C:254-259, or a word): the claim refuses it by name
    std::string    inletDirectionForm;
    // the geometric velocity inlets (swirlInletVelocity, cylindricalInletVelocity, swirlFlowRateInletVelocity): `origin`
    // (cylindrical's old name `centre`) and `axis` as `(x y z)`, and their scalar Function1s by key -- axialVelocity,
    // radialVelocity, tangentialVelocity, rpm, flowRate -- as `constant <v>`, a bare value, `table (...)` or
    // `polynomial (...)`; any other form's first word under geomF1Unparsed, which the claim refuses by name
    bool           hasGeomOrigin = false;
    vector         geomOrigin{0, 0, 0};
    bool           hasGeomAxis = false;
    vector         geomAxis{0, 0, 0};
    std::map<std::string, Function1>   geomF1;
    std::map<std::string, std::string> geomF1Unparsed;
    // rotatingWallVelocity: origin, axis and a constant omega
    vector         rwOrigin{0, 0, 0};
    vector         rwAxis{0, 0, 0};
    scalar         rwOmega = 0;
    bool           hasRwOmega = false;
    std::string    vhAlphaName;
    // variableHeightFlowRate: `lowerBound` and `upperBound`, both mandatory (...FvPatchField.C:81-82)
    bool           hasLowerBound = false;
    bool           hasUpperBound = false;
    scalar         lowerBound   = 0.0;
    scalar         upperBound   = 0.0;
    // permeableAlphaPressureInletOutletVelocity and prghPermeableAlphaTotalPressure: `alphaMin` (default
    // 1) beside the `alpha` name above (default `none`), and the second one's reference pressure `p`, a
    // PatchFunction1 that brae reads as `uniform <value>` or a bare value
    bool           hasAlphaMin  = false;
    scalar         alphaMin     = 1.0;
    // porousBafflePressure (a fixedJump cyclic): `D` and `I` are Function1s, read as `constant <value>`
    // or a bare value; `length` is a scalar; `uniformJump` defaults false; `jump` is MUST_READ on the
    // owner side and read as `uniform <value>`; `relax` (default -1, off) and `minJump` are fixedJump's.
    // Anything else in those slots is named here and refused where the patch is built.
    bool           hasBaffleD = false;
    bool           hasBaffleI = false;
    bool           hasBaffleLength = false;
    scalar         baffleD = 0.0;
    scalar         baffleI = 0.0;
    scalar         baffleLength = 0.0;
    bool           uniformJump = false;
    bool           hasJump = false;
    bool           jumpIsUniform = true;
    scalar         jumpUniform = 0.0;
    std::vector<scalar> jumpValues;      // `nonuniform`: what OpenFOAM writes once rho varies along the baffle
    bool           hasJumpRelax = false;
    bool           hasMinJump = false;
    std::string    baffleUnsupported;
    // fan (fanFvPatchField, a uniformJump cyclic): `jumpTable`, the jump as a Function1 of the face velocity or the flow
    // rate (fanFvPatchFields.C:45-161), read as `polynomial N((c e) ...)`, an inline `table`, `constant <v>` or a bare
    // value; `mode` (fanFvPatchField.C:82-110: velocity by default; `nonDimensional yes` and `uniformJump yes` are its
    // two older spellings). Anything else is named in fanUnsupported and refused where the patch is built.
    Function1      fanJumpTable;
    bool           hasFanJumpTable = false;
    std::string    fanMode;
    bool           fanNonDimensional = false;
    std::string    fanUnsupported;
    // swirlFanVelocity (swirlFanVelocityFvPatchField.C:144-176): the names of phi, p and rho (getOrDefault), origin (a
    // vector, defaulting to the patch's area-weighted centre), rpm (a Function1 of time, read on the owner side), fanEff
    // (1), rEff, rInner, rOuter (0) and useRealRadius (false); and fixedJump's vector `jump` (MUST_READ on the owner side,
    // fixedJumpFvPatchField.C:83-88), `uniform` or a `nonuniform` list. rpm is read as `constant <v>`, a bare value, an
    // inline `table` or `polynomial`; anything else, and fixedJump's relax/jump0/minJump, is named in swirlUnsupported and
    // refused where the patch is built.
    std::string    swirlPName = "p";
    std::string    swirlPhiName = "phi";
    std::string    swirlRhoName = "rho";
    vector         swirlOrigin{0, 0, 0};
    bool           hasSwirlOrigin = false;
    Function1      swirlRpm;
    bool           hasSwirlRpm = false;
    scalar         swirlFanEff = 1;
    scalar         swirlREff = 0;
    scalar         swirlRInner = 0;
    scalar         swirlROuter = 0;
    bool           swirlUseRealRadius = false;
    bool           hasSwirlJump = false;
    bool           swirlJumpUniform = true;
    vector         swirlJumpUniformValue{0, 0, 0};
    std::vector<vector> swirlJumpValues;
    std::string    swirlUnsupported;
    bool           swirlRpmGeneral = false;   // rpm in a form the shared parser reads (resolveFunction1Forms)
    bool           hasPrghP     = false;
    scalar         prghP        = 0.0;
    std::string    prghPUnsupported;
    // the first word of `p` (uniform, nonuniform, constant, a number, ...), and its nonuniform list: prghPressure and
    // alphaFixedPressure read p as a scalarField, which takes the two keywords only (Field.C:214-267)
    std::string    prghPForm;
    bool           prghPListUniform = false;
    T              prghPListUniformValue{};
    std::vector<T> prghPList;
    bool           extrapolateProfile = false;
    scalar         mixingLength = 0;
    // turbulentMixingLengthDissipationRateInlet's OWN `Cmu` (turbulentMixingLengthDissipationRateInlet-
    // FvPatchScalarField.C:91, getCheckOrDefault 0.09). It is the inlet's Cmu only when the turbulence
    // model's coeffDict carries none (:149 takes the model's first), which kEpsilon's constructor rules
    // out by adding one (kEpsilon.C:102-108, dimensionedType.C:389). turbulentMixingLengthFrequencyInlet
    // reads no such entry at all (...FrequencyInlet...C:137-138). Parsed so the precedence lives in the
    // patch class rather than in an unhandled-key skip.
    scalar         Cmu          = 0.09;
    // surfaceNormalFixedValue / uniformNormalFixedValue: SCALAR refValue; the BC builds U_b = refValue * face_normal.
    bool                hasNormalRef     = false;
    bool                normalRefUniform = false;
    scalar              normalRefUniformValue = 0;
    std::vector<scalar> normalRefValues;
    // ...and the optional `ramp` Function1 of time that multiplies U_b at every updateCoeffs
    // (surfaceNormalFixedValueFvPatchVectorField.C:63-65, :155-166). Parsed into rampFunction1; the marker
    // unsupportedFunction1 = "ramp" stays set so that every driver refuses it unless it applies the ramp per
    // step and clears the marker itself (gpuSimpleFoam, acceptNormalRamp).
    Function1           rampFunction1;
    bool                hasRamp = false;
    // timeVaryingMappedFixedValue: the external boundaryData points + values (read here; the BC maps them to the faces).
    bool                hasMapData = false;
    std::vector<vector> mapPoints;
    std::vector<T>      mapValues;
    // ...and with more than one boundaryData time (MappedFile.C:520, every numeric directory a sample time), on a field a
    // driver interpolates in time (timeVaryingMappedTableFields): the times ascending, each one's sample values, and the
    // run's start time, the field file's own directory. Empty with one time, where mapValues is the whole profile.
    std::vector<scalar>         mapTimes;
    std::vector<std::vector<T>> mapTimeValues;
    scalar                      mapStartTime = 0;
    // ...and `setAverage` (MappedFile.C:47): each boundaryData values file then carries its average after the list
    // (rawIOField read MUST_READ, MappedFile.C:370-374, rawIOField.C:37-48), the earliest time's in mapAverage and every
    // table time's in mapTimeAverages
    bool                        mapSetAverage = false;
    T                           mapAverage{};
    std::vector<T>              mapTimeAverages;
    // atmBoundaryLayerInlet{Velocity,K,Epsilon,Omega}: log-law ABL profile params (the BC evaluates the profile per
    // face from Cf). u* = kappa*|Uref|/ln((Zref+z0)/z0); U(z)=(u*/kappa)ln((z-d+z0)/z0)*flowDir; k=u*^2/sqrt(Cmu);
    // eps=u*^3/(kappa(z-d+z0)); omega=u*/(sqrt(Cmu)kappa(z-d+z0)); z = Cf.zDir.
    bool   hasABL = false;
    // OpenFOAM's atmBoundaryLayer `initABL` (default true): true sets the patch value to the profile at construction, false
    // keeps the file's `value` (atmBoundaryLayer.C:64; the Velocity/K/Epsilon constructors). OpenFOAM writes it false.
    bool   ablInit = true;
    // timeVaryingMappedFixedValue extras. mapMethod default is OF's PLANAR interpolation
    // (pointToPointPlanarInterpolation); `nearest` selects the matchPoints copy brae used to run for
    // EVERYTHING -- a silent substitution that staircased any profile coarser than the mesh. A key the
    // steady scope cannot honour lands in mapUnsupported and the factory refuses by name.
    bool        mapMethodNearest = false;
    bool        hasMapOffset = false;
    T           mapOffsetValue{};
    std::string mapUnsupported;
    scalar      mapFilterRadius = 0; label mapFilterSweeps = 0;   // refused only as the ENGAGED pair
    // `perturb`: the fraction of the bounding box the planar mapping perturbs the boundaryData points by before it
    // triangulates them (pointToPointPlanarInterpolation.C:215-221). OpenFOAM's default when the entry is absent,
    // MappedFile.C:48 getOrDefault 1e-5.
    scalar      mapPerturb = 1.0e-5;
    // `points`: the name of the sample points file in constant/boundaryData/<patch> (MappedFile.C:50 getOrDefault
    // "points", read at :497-503)
    std::string mapPointsName = "points";
    scalar ablUref = 0, ablZref = 0, ablZ0 = 0.1, ablD = 0, ablKappa = 0.41, ablCmu = 0.09;
    // YGCJ curve-fit coefficients (atmBoundaryLayer.C:70-71 getOrDefault; .H:178-179). The DEFAULTS
    // make sqrt(C1*log(..)+C2) exactly 1, which is the only profile brae computed before these were
    // parsed -- a case setting either got the default silently.
    scalar ablC1 = 0.0, ablC2 = 1.0;
    // atmNutkWallFunction's boundNut (clamp nut >= 0); z0 is stored in ablZ0. FALSE when the entry is absent: the
    // dictionary constructor's getOrDefault (atmNutkWallFunctionFvPatchScalarField.C:160). Only the (patch, internal
    // field) constructor starts at true (.C:133), and no case file reaches that one. This was true, so a case that
    // left boundNut out had its negative wall nut clipped to 0 where OpenFOAM keeps it.
    bool   atmBoundNut = false;
    // whether the entry named z0: atmNutkWallFunction's roughness has no default (PatchFunction1::New(p.patch(), "z0", dict),
    // atmNutkWallFunctionFvPatchScalarField.C:161), so the entry is refused without it and ablZ0's 0.1 never stands in
    bool   hasAblZ0 = false;
    // z0's two other PatchFunction1 forms (PatchFunction1New.C:93-108, makePatchFunction1s.C): a nonuniform list, one value
    // per face (ConstantField), and a table of time, one value on every face at a time (UniformValueField over Table), read as
    // `z0 table (...)` or as OpenFOAM writes it back, `z0 table;` with `z0Coeffs { values (...); }` (Table.C:103-124). The
    // five atmospheric wall functions evaluate them (atmZ0Faces, fv_patch_field.cuh); unsupportedFunction1 still names them
    // ("z0 nonuniform", "z0 table"), so every other reader of z0 (atmBoundaryLayerInlet*) refuses them as before
    std::vector<scalar> ablZ0Values;
    bool   hasAblZ0Values = false;
    Function1 ablZ0Table;
    bool   hasAblZ0Table = false;
    // `z0 table;` read, its z0Coeffs not yet
    bool   ablZ0TablePending = false;
    // nutUSpaldingWallFunction's Newton controls, OpenFOAM's defaults when the entry is absent
    // (nutUSpaldingWallFunctionFvPatchScalarField.C:256-257, getOrDefault maxIter 10, tolerance 0.01). Recorded on every entry
    // that carries them; only the Spalding patch reads them. brae used to stop every Newton at these defaults whatever the case
    // said: the official occDrivAerStaticMesh sets `tolerance 1e-9` on every car wall
    scalar nutTolerance = 0.01;
    label  nutMaxIter = 10;
    // epsilonWallFunction `lowReCorrection` (epsilonWallFunctionFvPatchScalarField.C:414,
    // getOrDefault("lowReCorrection", false)). On a face with y+ < yPlusLam it switches epsilon from the
    // log form to the VISCOUS one AND drops that face's wall production entirely -- see kEpsilon_cpp.
    bool   epsLowRe = false;
    vector ablFlowDir{1, 0, 0}, ablZDir{0, 0, 1};
    // whether an atmBoundaryLayerInlet* entry named each of the profile's entries. atmBoundaryLayer's dictionary
    // constructor reads all six with no default (atmBoundaryLayer.C:75-80: Function1::New for flowDir, zDir, Uref and Zref,
    // PatchFunction1::New for z0 and d), so OpenFOAM stops at the read without one; the defaults above never stand in.
    bool   hasAblFlowDir = false;
    bool   hasAblZDir = false;
    bool   hasAblUref = false;
    bool   hasAblZref = false;
    bool   hasAblD = false;
    // THE GENERIC FAMILY (unit U14). uniformFixedGradient, uniformInletOutlet, uniformMixed and scaledFixedValue with
    // their Function1s in a constant form ARE fixedGradient, inletOutlet, mixed and fixedValue: each one's updateCoeffs
    // sets its base class's coefficients from the Function1 at the current time and calls the base's
    // (uniformFixedGradientFvPatchField.C:145-166, uniformInletOutletFvPatchField.C:154-176,
    // uniformMixedFvPatchField.C:199-243, scaledFixedValueFvPatchField.C:160-178), so a constant gives the base class
    // exactly, at every time. The reader reads them into the base class's slots and gives the entry the base's type
    // (finishGenericEntry); genericType keeps the case's own name for the writers. A form that varies in time or along
    // the patch (table, polynomial, sine, ...) is named in unsupportedFunction1 and the factory refuses it.
    std::string    genericType;
    // scaledFixedValue's `scale` (a constant PatchFunction1<scalar>) and its `refValue` sub-dictionary's own type and
    // value (scaledFixedValueFvPatchField.C:65-66)
    bool           hasScale = false;
    scalar         scale = 1;
    std::string    scaledRefType;
    bool           hasScaledRef = false;
    bool           scaledRefUniform = false;
    T              scaledRefUniformValue{};
    std::vector<T> scaledRefValues;
    // fixedProfile (fixedProfileFvPatchField.C:72-88): `profile`, a Function1<Type> of the face centre's distance
    // (dir & Cf) - origin, read as `table ((x v) ...)` or `polynomial ((c e) ...)` (a vector's coefficients and
    // exponents each a vector, PolynomialEntry.C:147-160 per component); `direction` and `origin`. The factory
    // evaluates it on the patch's face centres; any other form is named in unsupportedFunction1
    bool           hasProfile = false;
    bool           profileIsPolynomial = false;
    std::vector<std::pair<scalar, T>> profileTable;
    std::vector<std::pair<T, T>>      profilePolynomial;
    TableKeys      profileKeys;   // the table's outOfBounds and interpolationScheme (applyTableKeys)
    bool           hasProfileDirection = false;
    vector         profileDirection{0, 0, 0};
    bool           hasProfileOrigin = false;
    scalar         profileOrigin = 0;
    // uniformMixed's three entries, as read (the writer echoes them under their own keys); finishGenericEntry fills the
    // mixed slots from them
    bool           hasUmValue = false;
    bool           hasUmGradient = false;
    bool           hasUmFraction = false;
    // THE WALL VELOCITIES OF UNIT U12 (half B). translatingWallVelocity's `U`, a Function1<vector> of time
    // (translatingWallVelocityFvPatchVectorField.C:56, Function1<vector>::New("U", dict)), read in its constant forms
    // (`constant (x y z)` or the bare vector); any other form is named in twUForm and refused by the factory
    bool           hasTwU = false;
    vector         twU{0, 0, 0};
    std::string    twUForm;
    // fixedNormalSlip's `fixedValue`, a MUST_READ Field<Type> (fixedNormalSlipFvPatchField.C:71); partialSlip's
    // `refValue` is the hasRefValue slots above (partialSlipFvPatchField.C:73, :79-80, LAZY_READ, zero when absent)
    bool           hasFnsValue = false;
    bool           fnsUniform = false;
    T              fnsUniformValue{};
    std::vector<T> fnsValues;
    // `writeValue` (partialSlipFvPatchField.C:75, fixedNormalSlipFvPatchField.C:72, getOrDefault false)
    bool           slipWriteValue = false;
    // rotatingPressureInletOutletVelocity's `omega`, a Function1<vector> of time evaluated once, at construction
    // (rotatingPressureInletOutletVelocityFvPatchVectorField.C:39, :92-94), read in its constant forms; any other form is
    // named in rpOmegaForm and refused where the patch is claimed
    bool           hasRpOmega = false;
    vector         rpOmega{0, 0, 0};
    std::string    rpOmegaForm;
    // fixedNormalInletOutletVelocity: `fixTangentialInflow` (dict.lookup, a Switch, mandatory:
    // fixedNormalInletOutletVelocityFvPatchVectorField.C:68) as read and as written back, and the `normalVelocity`
    // sub-dictionary's condition (fvPatchVectorField::New, :69-72): its type, its value, and the first other key it holds
    bool           hasFniovTangential = false;
    bool           fniovTangential = false;
    std::string    fniovTangentialToken;
    bool           hasFniovNormal = false;
    std::string    fniovNormalType;
    bool           hasFniovNormalValue = false;
    bool           fniovNormalUniform = false;
    T              fniovNormalUniformValue{};
    std::vector<T> fniovNormalValues;
    std::string    fniovNormalOther;
    // directionMixed's symmTensor valueFraction (directionMixedFvPatchField.C:84, `valueFraction_("valueFraction", dict,
    // p.size())`): read into its own slot, not the scalar mixed fraction's
    bool                    hasDmVf = false;
    bool                    dmVfUniform = true;
    symmTensor              dmVfUniformValue{};
    std::vector<symmTensor> dmVfValues;
    // fixedMean's and fixedMeanOutletInlet's `meanValue`, a Function1<Type> OpenFOAM requires (fixedMeanFvPatchField.C:54,
    // fixedMeanOutletInletFvPatchField.C:55). The constant forms, a bare value or `constant <value>`, are held;
    // meanValueForm names any other (a table, a sine, a sub-dictionary) for the refusal of the driver that would update it.
    bool           hasMeanValue = false;
    T              meanValue{};
    std::string    meanValueForm;
    // copiedFixedValue's `sourceFieldName` (copiedFixedValueFvPatchScalarField.C:54, mandatory)
    std::string    sourceFieldName;
};

template <typename T>
struct FieldData
{
    bool                          internalUniform = true;
    T                             internalUniformValue{};
    std::vector<T>                internalField;   // when nonuniform
    std::vector<PatchFieldData<T>> boundary;
    // the boundaryField keywords left as values, which name no patch field: whether each was quoted (a pattern), and how
    // many pattern entries of `boundary` came before its last write, the place the patterns are tried in
    struct Value
    {
        std::string name;
        bool        pattern = false;
        std::size_t patternsBefore = 0;
    };
    std::vector<Value> boundaryValues;
};

// Read "uniform <v>" or "nonuniform List<...> N ( ... )".
template <typename T>
inline void readUniformOrList(
    TokenStream& ts,
    bool& uniform,
    T& uval,
    std::vector<T>& vals)
{
    const std::string mode = ts.next();
    if (mode == "uniform")
    {
        uniform = true;
        uval = readFoamValue<T>(ts);
    }
    else   // nonuniform
    {
        uniform = false;
        ts.next();                 // List<scalar> / List<vector>
        const label n = ts.nextLabel();
        ts.expect("(");
        vals.resize(n);
        for (label i = 0; i < n; ++i)
            vals[i] = readFoamValue<T>(ts);
        ts.expect(")");
    }
}

// Read "uniform <v>" / "nonuniform List<...>" OR the OF self-reference "$internalField" (copy the internalField
// entry). Used by value / inletValue / freestreamValue, any of which may be written as $internalField.
// Does this token start a numeric literal? Used to spot a bare (keyword-less) value entry.
inline bool isFoamNumber(const std::string& t)
{
    if (t.empty()) return false;
    const char c = t[0];
    return (c >= '0' && c <= '9') || c == '-' || c == '+' || c == '.';
}

// OF v2412 writes atmBoundaryLayer's Uref/Zref/z0/d as Function1 and flowDir/zDir as PatchFunction1,
// so a field WRITTEN by OpenFOAM reads `flowDir constant (1 0 0);` where the tutorial's own
// include/ABLConditions has the bare `flowDir (1 0 0);`. Both are the same entry: OF's Function1 parser
// accepts a bare value as shorthand for `constant <v>`. Consume the keyword so the caller sees the value.
// Anything else (table / polynomial / sine / coded) IS time-varying: name it so dispatch can refuse,
// because reading past it would leave the caller's scalar/vector at its default and look like a run.
// A Function1 table's points, `N((x y) ...)` or `((x y) ...)`, the count optional (TableBase's List<Tuple2>), the cursor on
// the count or the '('; left after the closing ')'
inline std::vector<std::pair<scalar, scalar>> readScalarTablePoints(TokenStream& ts)
{
    if (ts.peek() != "(")
    {
        ts.next();   // the count
    }
    ts.expect("(");
    std::vector<std::pair<scalar, scalar>> pts;
    while (ts.peek() != ")")
    {
        ts.expect("(");
        const scalar x = ts.nextScalar();
        const scalar y = ts.nextScalar();
        ts.expect(")");
        pts.emplace_back(x, y);
    }
    ts.expect(")");
    return pts;
}

inline bool takeConstantFunction1(TokenStream& ts, std::string& unsupported, const std::string& key)
{
    const std::string m = ts.peek();
    if (m == "constant" || m == "uniform")
    {
        ts.next();
        return true;
    }
    if (m == "(" || isFoamNumber(m)) return true;      // bare value: OF's own shorthand
    unsupported = key + " " + m;
    skipToSemicolon(ts, 0);
    return false;
}
// OF Function1 accepts a BARE value as shorthand for `constant <v>`: `uniformValue (0 0 0);` and
// `uniformValue 5;` are constants, not tables. brae required the keyword, so a bare vector was
// classified as an unsupported Function1 and the case refused -- simpleFoam/turbineSiting's terrain
// patch is exactly `uniformFixedValue` with `uniformValue (0 0 0)`.
template <typename T>
inline T readBareFoamValue(TokenStream& ts, const std::string& first);

template <>
inline scalar readBareFoamValue<scalar>(TokenStream& ts, const std::string& first)
{
    (void)ts;
    return static_cast<scalar>(foamRoundUnderflow(std::strtod(first.c_str(), nullptr)));
}

template <>
inline vector readBareFoamValue<vector>(TokenStream& ts, const std::string& first)
{
    // `first` is already the '('; the three components and the ')' remain.
    (void)first;
    vector v{};
    v.x = ts.nextScalar();
    v.y = ts.nextScalar();
    v.z = ts.nextScalar();
    ts.expect(")");
    return v;
}

template <>
inline symmTensor readBareFoamValue<symmTensor>(TokenStream& ts, const std::string& first)
{
    // `first` is already the '('; the six components (xx xy xz yy yz zz) and the ')' remain.
    (void)first;
    symmTensor t{};
    t.xx = ts.nextScalar();
    t.xy = ts.nextScalar();
    t.xz = ts.nextScalar();
    t.yy = ts.nextScalar();
    t.yz = ts.nextScalar();
    t.zz = ts.nextScalar();
    ts.expect(")");
    return t;
}

// fan's operating mode as its dictionary constructor resolves it (fanFvPatchField.C:82-110): `mode`, velocity by
// default; when that is velocity (given or by default) the older switches apply in order, `nonDimensional` making it
// nonDimensional and then `uniformJump` making it uniformVelocity, so both on end in uniformVelocity. Any other mode is
// returned as written, for the factory to refuse by name
template <typename T>
inline std::string fanOperatingMode(const PatchFieldData<T>& p)
{
    std::string mode = p.fanMode.empty() ? std::string("velocity") : p.fanMode;
    if (mode == "velocity")
    {
        if (p.fanNonDimensional)
        {
            mode = "nonDimensional";
        }
        if (p.uniformJump)
        {
            mode = "uniformVelocity";
        }
    }
    return mode;
}

// One of swirlFanVelocity's entries (PatchFieldData::swirl*), `key` already taken: the names getOrDefault reads, origin,
// the scalars, useRealRadius, rpm as Function1<scalar>::New's inline forms (Function1New.C: `constant <v>`, a bare value,
// `table ((t v) ...)`, `polynomial ((c e) ...)`), and fixedJump's vector `jump`. fixedJump's relax, jump0 and minJump
// (fixedJumpFvPatchField.C:79-91), and any other rpm form, are named in swirlUnsupported.
template <typename T>
inline void readSwirlFanEntry(
    TokenStream& ts,
    const std::string& key,
    PatchFieldData<T>& p)
{
    if (key == "p" || key == "phi" || key == "rho")
    {
        const std::string w = ts.next();
        ts.expect(";");
        if (key == "p")
        {
            p.swirlPName = w;
        }
        else if (key == "phi")
        {
            p.swirlPhiName = w;
        }
        else
        {
            p.swirlRhoName = w;
        }
    }
    else if (key == "origin")
    {
        ts.expect("(");
        p.swirlOrigin = readBareFoamValue<vector>(ts, "(");
        ts.expect(";");
        p.hasSwirlOrigin = true;
    }
    else if (key == "fanEff" || key == "rEff" || key == "rInner" || key == "rOuter")
    {
        const scalar v = ts.nextScalar();
        ts.expect(";");
        if (key == "fanEff")
        {
            p.swirlFanEff = v;
        }
        else if (key == "rEff")
        {
            p.swirlREff = v;
        }
        else if (key == "rInner")
        {
            p.swirlRInner = v;
        }
        else
        {
            p.swirlROuter = v;
        }
    }
    else if (key == "useRealRadius")
    {
        p.swirlUseRealRadius = ofSwitchToken(ts, ts.next(), "useRealRadius");
        ts.expect(";");
    }
    else if (key == "rpm")
    {
        std::string w = ts.next();
        if (w == "constant")
        {
            w = ts.next();
        }
        if (isFoamNumber(w))
        {
            p.swirlRpm = Function1::constant(foamReadScalar(w));
            p.hasSwirlRpm = true;
            ts.expect(";");
        }
        else if ((w == "table" || w == "polynomial") && ts.peek() != ";")
        {
            if (ts.peek() != "(")
            {
                ts.next();   // a leading count
            }
            ts.expect("(");
            std::vector<std::pair<scalar, scalar>> pts;
            while (ts.peek() != ")")
            {
                ts.expect("(");
                const scalar a = ts.nextScalar();
                const scalar b = ts.nextScalar();
                ts.expect(")");
                pts.emplace_back(a, b);
            }
            ts.expect(")");
            ts.expect(";");
            p.swirlRpm = (w == "table") ? Function1::table(std::move(pts)) : Function1::polynomial(std::move(pts));
            p.hasSwirlRpm = true;
        }
        else
        {
            // any other Function1 form (a sine, a ramp, a table's dictionary or file forms, ...): read after the entry
            // from the patch dictionary by the shared parser (resolveFunction1Forms), as Function1<scalar>::New reads it
            p.swirlRpmGeneral = true;
            if (w == "{")
            {
                for (int depth = 1; depth > 0;)
                {
                    const std::string t = ts.next();
                    if (t == "{")
                    {
                        ++depth;
                    }
                    else if (t == "}")
                    {
                        --depth;
                    }
                }
            }
            else if (!skipToSemicolon(ts))
            {
                ts.expect(";");
            }
        }
    }
    else if (key == "jump")
    {
        if (ts.peek() != "uniform" && ts.peek() != "nonuniform")
        {
            p.swirlUnsupported = "a `jump` that is neither `uniform <vector>` nor a `nonuniform` list";
            if (!skipToSemicolon(ts))
            {
                ts.expect(";");
            }
            return;
        }
        readUniformOrList(ts, p.swirlJumpUniform, p.swirlJumpUniformValue, p.swirlJumpValues);
        ts.expect(";");
        p.hasSwirlJump = true;
    }
    else
    {
        // relax, jump0, minJump
        p.swirlUnsupported = "`" + key + "`, fixedJump's relaxation or floor of the jump (fixedJumpFvPatchField.C:79-91, "
                             ":136-213), which is not ported";
        if (!skipToSemicolon(ts))
        {
            ts.expect(";");
        }
    }
}

// A generic-family (U14) Function1 or PatchFunction1 entry in a form constant in time and along the patch:
// `constant <v>`, `uniform <v>` or a bare <v> (Function1New.C:41-62 and makeFunction1s.C:54, Uniform; PatchFunction1New.C
// :76-113), and for a PatchFunction1 `nonuniform List<..> N (...)` too (ConstantField, PatchFunction1New.C:100-113).
// Any other form (table, polynomial, sine, square, csvFile, a dictionary) varies, so it is named in `unsupported` for
// the factory to refuse and its tokens are skipped. True: the value was read and its ';' is next. False: skipped, and
// a ';' may follow (the patch loop skips a lone ';').
template <typename V>
inline bool readGenericConstant(
    TokenStream&       ts,
    const std::string& key,
    bool               patchFunction1,
    bool&              uniform,
    V&                 uniformValue,
    std::vector<V>&    values,
    std::string&       unsupported)
{
    const std::string m = ts.peek();
    if (m == "constant" || m == "uniform")
    {
        ts.next();
        uniform = true;
        uniformValue = readFoamValue<V>(ts);
        return true;
    }
    if (m == "(" || isFoamNumber(m))
    {
        ts.next();
        uniform = true;
        uniformValue = readBareFoamValue<V>(ts, m);
        return true;
    }
    if (m == "nonuniform" && patchFunction1)
    {
        readUniformOrList(ts, uniform, uniformValue, values);
        return true;
    }
    if (unsupported.empty())
    {
        unsupported = key + " " + (m == "{" ? std::string("(a dictionary)") : m);
    }
    skipToSemicolon(ts, 0);
    return false;
}

// One term of a polynomial Function1 of a vector: `((c c c) (e e e))`, the coefficient and the exponent per component
// (PolynomialEntry.C:76-89 reads a List<Tuple2<Type, Type>>; :147-160 evaluates cmptMultiply(coeff, pow(x, exp)) per
// component). A scalar's term is `(c e)`.
template <typename V>
inline std::pair<V, V> readPolynomialTerm(TokenStream& ts)
{
    ts.expect("(");
    const V c = readFoamValue<V>(ts);
    const V e = readFoamValue<V>(ts);
    ts.expect(")");
    return {c, e};
}

// fixedProfile's `profile` (Function1<Type>::New, fixedProfileFvPatchField.C:73): `table ((x v) ...)` (TableBase, a
// list of (x value) pairs, `N (...)` or `(...)`) or `polynomial ((c e) ...)`. Every other form is named in
// unsupportedFunction1 and skipped. True: read, its ';' next.
template <typename T>
inline bool readProfileFunction1(TokenStream& ts, PatchFieldData<T>& p)
{
    const std::string m = ts.peek();
    if (m == "table" || m == "polynomial")
    {
        ts.next();
        if (ts.peek() == ";")
        {
            // the `profile table;` + profileCoeffs { values ...; } spelling (Function1New.C:123-132 reads the
            // coefficients from <key>Coeffs): not read here, so named and refused
            if (p.unsupportedFunction1.empty()) p.unsupportedFunction1 = "profile " + m + " with profileCoeffs";
            return false;
        }
        if (isFoamNumber(ts.peek())) ts.next();
        ts.expect("(");
        while (!ts.eof() && ts.peek() != ")")
        {
            if (m == "table")
            {
                ts.expect("(");
                const scalar x = ts.nextScalar();
                const T v = readFoamValue<T>(ts);
                ts.expect(")");
                p.profileTable.emplace_back(x, v);
            }
            else
            {
                p.profilePolynomial.push_back(readPolynomialTerm<T>(ts));
            }
        }
        ts.expect(")");
        p.hasProfile = true;
        p.profileIsPolynomial = (m == "polynomial");
        return true;
    }
    if (p.unsupportedFunction1.empty())
    {
        p.unsupportedFunction1 = "profile " + (m == "{" ? std::string("(a dictionary)") : m);
    }
    skipToSemicolon(ts, 0);
    return false;
}

// The generic family's entries, once the patch dictionary is read (see PatchFieldData::genericType): a constant form
// takes its base class's slots and type; anything the factory must refuse is left named.
template <typename T>
inline void finishGenericEntry(PatchFieldData<T>& p)
{
    if (p.type != "uniformFixedGradient" && p.type != "uniformInletOutlet" && p.type != "uniformMixed"
     && p.type != "scaledFixedValue" && p.type != "fixedProfile")
    {
        return;
    }
    if (p.type == "scaledFixedValue" && p.hasScaledRef && p.scaledRefType != "fixedValue" && p.unsupportedFunction1.empty())
    {
        p.unsupportedFunction1 = "refValue of type " + (p.scaledRefType.empty() ? std::string("<none>") : p.scaledRefType);
    }
    // a form brae does not evaluate: the entry keeps its own type, and the factory refuses it by name
    if (!p.unsupportedFunction1.empty()) return;
    // BRAE_CONTROL_GENERIC_FUNCTION1_IGNORED=1: a gate's CONTROL, deliberately wrong -- each condition's own Function1
    // left out, so it runs as its row's wrong form: uniformFixedGradient's gradient zero, uniformInletOutlet's inflow
    // value the `value` entry, uniformMixed's blend a fixed value (or, gradient only, a zero gradient),
    // scaledFixedValue's scale 1 (tests/bc_rows/rows_gen.py)
    static const bool ignored = std::getenv("BRAE_CONTROL_GENERIC_FUNCTION1_IGNORED") != nullptr;
    if (ignored)
    {
        if (p.type == "uniformFixedGradient")
        {
            p.gradientUniform = true;
            p.gradientUniformValue = T{};
            p.gradientValues.clear();
        }
        else if (p.type == "uniformInletOutlet" && p.hasValue)
        {
            p.inletUniform = p.valueUniform;
            p.inletUniformValue = p.uniformValue;
            p.inletValues = p.values;
        }
        else if (p.type == "uniformMixed")
        {
            p.hasUmFraction = false;
            p.hasUmGradient = p.hasUmGradient && !p.hasUmValue;
            p.gradientUniform = true;
            p.gradientUniformValue = T{};
            p.gradientValues.clear();
        }
        else if (p.type == "scaledFixedValue")
        {
            p.scale = 1;
        }
    }
    if (p.type == "fixedProfile")
    {
        // fixedValue with its face values from the profile, computed where the face centres are (the factory,
        // makeFixedProfile); the file's `value` is not read (NO_READ, fixedProfileFvPatchField.C:71), so it is dropped
        // here and nothing can take it for the profile. An incomplete entry keeps its type and is refused
        if (!p.hasProfile || !p.hasProfileDirection || !p.hasProfileOrigin) return;
        p.hasValue = false;
        p.valueUniform = false;
        p.values.clear();
        p.genericType = p.type;
        p.type = "fixedValue";
        return;
    }
    if (p.type == "uniformFixedGradient")
    {
        // uniformGradient is MUST_READ (PatchFunction1::New, uniformFixedGradientFvPatchField.C:66-69); without a
        // `value` the constructor extrapolates and evaluates (:73-80), which fixedGradient's evaluate does from the
        // cells (fixedGradientFvPatchField.C, evaluate) as brae's FixedGradientPatchField does
        if (!p.hasGradient)
            throw std::runtime_error("brae: patch " + p.name + " is uniformFixedGradient with no `uniformGradient`, "
                                     "which OpenFOAM requires (Missing or invalid PatchFunction1 entry)");
        p.genericType = p.type;
        p.type = "fixedGradient";
    }
    else if (p.type == "uniformInletOutlet")
    {
        // uniformInletValue is MUST_READ (Function1::New, uniformInletOutletFvPatchField.C:73-76); refValue is its
        // value, and without a `value` entry the patch takes refValue, not the cells (:80-84)
        if (!p.hasInletValue)
            throw std::runtime_error("brae: patch " + p.name + " is uniformInletOutlet with no `uniformInletValue`, "
                                     "which OpenFOAM requires");
        if (p.hasInletValue && !p.hasValue)
        {
            p.hasValue = true;
            p.valueUniform = p.inletUniform;
            p.uniformValue = p.inletUniformValue;
            p.values = p.inletValues;
        }
        p.inletKey = "inletValue";
        p.genericType = p.type;
        p.type = "inletOutlet";
    }
    else if (p.type == "uniformMixed")
    {
        // uniformMixedFvPatchField.C:73-125: uniformValue and uniformGradient each NewIfPresent, at least one of them,
        // uniformValueFraction MUST_READ when both are given; updateCoeffs (:199-243) then sets refValue (or zero),
        // refGrad (or zero) and valueFraction: the given one with both, 1 with the value alone, 0 with the gradient
        if (!p.hasUmValue && !p.hasUmGradient)
            throw std::runtime_error("brae: patch " + p.name + " is uniformMixed with neither `uniformValue` nor "
                                     "`uniformGradient`, which OpenFOAM refuses (uniformMixedFvPatchField.C:105-115)");
        if (p.hasUmValue && p.hasUmGradient && !p.hasUmFraction)
            throw std::runtime_error("brae: patch " + p.name + " is uniformMixed with uniformValue and uniformGradient "
                                     "and no `uniformValueFraction`, which OpenFOAM then requires "
                                     "(uniformMixedFvPatchField.C:89-101)");
        if (!p.hasUmValue)
        {
            p.refValueUniform = true;
            p.refValueUniformValue = T{};
        }
        if (!p.hasUmGradient)
        {
            p.gradientUniform = true;
            p.gradientUniformValue = T{};
        }
        if (!(p.hasUmValue && p.hasUmGradient))
        {
            p.vfUniform = true;
            p.vfUniformValue = p.hasUmValue ? scalar(1) : scalar(0);
            p.vfValues.clear();
        }
        p.hasRefValue = true;
        p.hasGradient = true;
        p.hasValueFraction = true;
        p.genericType = p.type;
        p.type = "mixed";
    }
    else if (p.type == "scaledFixedValue")
    {
        // scaledFixedValueFvPatchField.C:57-75: `scale` MUST_READ, `refValue` a sub-dictionary that must build a
        // fixedValue-derived condition (:67-72 FatalIOError otherwise); the patch is s*refValue at construction (:74,
        // the `value` entry is not read: NO_READ at :64) and at every updateCoeffs (:160-178). brae carries refValue
        // as a plain fixedValue
        if (!p.hasScale)
            throw std::runtime_error("brae: patch " + p.name + " is scaledFixedValue with no `scale`, which OpenFOAM "
                                     "requires");
        if (!p.hasScaledRef)
            throw std::runtime_error("brae: patch " + p.name + " is scaledFixedValue with no `refValue` dictionary "
                                     "holding a `value`, which OpenFOAM requires");
        if constexpr (std::is_same_v<T, scalar> || std::is_same_v<T, vector>)
        {
            p.hasValue = true;
            p.valueUniform = p.scaledRefUniform;
            p.uniformValue = p.scaledRefUniformValue * p.scale;
            p.values.clear();
            for (const T& v : p.scaledRefValues)
            {
                p.values.push_back(v * p.scale);
            }
        }
        else
        {
            throw std::runtime_error("brae: patch " + p.name + " is scaledFixedValue on a field brae does not scale");
        }
        p.genericType = p.type;
        p.type = "fixedValue";
    }
}


template <typename T>
inline void readValueOrInternal(
    TokenStream& ts,
    const FieldData<T>& fd,
    bool& uniform,
    T& uval,
    std::vector<T>& vals)
{
    if (ts.peek() == "$internalField")
    {
        ts.next();
        uniform = fd.internalUniform;
        uval = fd.internalUniformValue;
        vals = fd.internalField;
    }
    // A BARE value, i.e. no `uniform`/`nonuniform` keyword: `inletValue (0 0 0);`. OpenFOAM tolerates
    // these because a boundary condition only reads the entries it cares about -- gasMixing's
    // pressureInletOutletVelocity carries an `inletValue` that OF's implementation never looks at, so OF
    // runs the case fine. brae parsed every known key unconditionally and died with
    // "TokenStream: expected '(' got '0'", failing on a file OpenFOAM accepts and, worse, failing BEFORE
    // reaching its own legitimate refusal (nutUWallFunction), so the message pointed at the wrong thing.
    else if (ts.peek() == "(" || isFoamNumber(ts.peek()))
    {
        uniform = true;
        uval = readFoamValue<T>(ts);
        vals.clear();
    }
    else readUniformOrList(ts, uniform, uval, vals);
}

// timeVaryingMappedFixedValue boundaryData
// Read an OF boundaryData list file: [comments] N ( v1 v2 ... ). Comments are stripped by the tokenizer.
template <typename V>
inline std::vector<V> readBoundaryDataList(const std::string& file)
{
    TokenStream ts(file);
    const label n = ts.nextLabel();
    ts.expect("(");
    std::vector<V> vals(n);
    for (label i = 0; i < n; ++i)
        vals[i] = readFoamValue<V>(ts);
    return vals;   // closing ')' not required by the mapper
}
// ...and the same file read as rawIOField reads it under setAverage (rawIOField.C:37-48, readAverage MUST_READ from
// MappedFile.C:370): the list, then its average, which OpenFOAM requires (a file without it stops OpenFOAM there)
template <typename V>
inline std::vector<V> readBoundaryDataList(
    const std::string& file,
    V& average)
{
    TokenStream ts(file);
    const label n = ts.nextLabel();
    ts.expect("(");
    std::vector<V> vals(n);
    for (label i = 0; i < n; ++i)
    {
        vals[i] = readFoamValue<V>(ts);
    }
    ts.expect(")");
    if (ts.eof())
    {
        throw std::runtime_error("brae: timeVaryingMappedFixedValue with setAverage: " + file + " has no average after "
                                 "its values, which OpenFOAM reads MUST_READ there (rawIOField.C:43-47, "
                                 "MappedFile.C:370).");
    }
    average = readFoamValue<V>(ts);
    return vals;
}
// The fields whose timeVaryingMappedFixedValue patches the running driver interpolates in time at every update of the
// field (TimeVaryingMappedPatchField::valueAt): a driver that does names them before it reads the field; on any other
// field, and under any other driver, a boundaryData directory with more than one time is refused (readTimeVaryingMapped)
inline std::vector<std::string>& timeVaryingMappedTableFields()
{
    static std::vector<std::string> fields;
    return fields;
}

// Read constant/boundaryData/<patch>/{points, <earliestTime>/<field>}. Steady simpleFoam: the earliest boundaryData
// time IS the (constant) profile (no time interpolation). The BC then maps these points->faces (nearest).
template <typename T>
inline void readTimeVaryingMapped(
    const std::string& fieldPath,
    const std::string& patchName,
    PatchFieldData<T>& p)
{
    namespace fs = std::filesystem;
    const std::size_t s1 = fieldPath.rfind('/');
    const std::string field   = fieldPath.substr(s1 + 1);
    const std::string timeP   = fieldPath.substr(0, s1);
    const std::string caseDir = timeP.substr(0, timeP.rfind('/'));
    const std::string bd = caseDir + "/constant/boundaryData/" + patchName;
    std::string best;
    double bestT = 1e300;
    for (const auto& e : fs::directory_iterator(bd))
    {
        if (!e.is_directory()) continue;
        try
        {
            const double t = std::stod(e.path().filename().string());
            if (t < bestT)
            {
                bestT = t;
                best = e.path().filename().string();
            }
        }
        catch (...) {}
    }
    if (best.empty()) return;
    // ALL numeric dirs are OF's sample times (MappedFile.C:520): more than one means the value
    // interpolates linearly in t -- on a steady solver, in ITERATION COUNT -- and ends holding the
    // LAST dir, while holding the smallest (what brae does) is exact only for a single dir. Refuse
    // the multi-dir table by name rather than run a different profile per iteration count.
    int nDirs = 0;
    for (const auto& e : fs::directory_iterator(bd))
    {
        if (!e.is_directory()) continue;
        try { (void)std::stod(e.path().filename().string()); ++nDirs; } catch (...) {}
    }
    // ...unless the driver interpolates this field in time at every update (timeVaryingMappedTableFields): then every time
    // is read, ascending, and the patch carries the table (TimeVaryingMappedPatchField::setTimeTable).
    // CONTROL BRAE_CONTROL_TVMAPPED_ONE_TIME=1: the table refused on every field, as before
    static const bool oneTime = std::getenv("BRAE_CONTROL_TVMAPPED_ONE_TIME") != nullptr;
    bool tableField = false;
    for (const std::string& f : timeVaryingMappedTableFields())
    {
        tableField = tableField || f == field;
    }
    if (nDirs > 1 && tableField && !oneTime)
    {
        std::vector<std::pair<double, std::string>> times;
        for (const auto& e : fs::directory_iterator(bd))
        {
            if (!e.is_directory()) continue;
            try
            {
                times.emplace_back(std::stod(e.path().filename().string()), e.path().filename().string());
            }
            catch (...) {}
        }
        std::sort(times.begin(), times.end());
        for (std::size_t k = 1; k < times.size(); ++k)
        {
            if (!(times[k].first > times[k - 1].first))
            {
                throw std::runtime_error(
                    "brae: timeVaryingMappedFixedValue on patch '" + patchName + "': the boundaryData directories '"
                    + times[k - 1].second + "' and '" + times[k].second + "' name the same time.");
            }
        }
        for (const auto& t : times)
        {
            p.mapTimes.push_back(static_cast<scalar>(t.first));
            if (p.mapSetAverage)
            {
                T average{};
                p.mapTimeValues.push_back(readBoundaryDataList<T>(bd + "/" + t.second + "/" + field, average));
                p.mapTimeAverages.push_back(average);
            }
            else
            {
                p.mapTimeValues.push_back(readBoundaryDataList<T>(bd + "/" + t.second + "/" + field));
            }
        }
    }
    else if (nDirs > 1)
        throw std::runtime_error(
            "brae: timeVaryingMappedFixedValue on patch '" + patchName + "' has " +
            std::to_string(nDirs) + " boundaryData time directories, a table OpenFOAM interpolates in the "
            "run's time at every update (MappedFile.C:655-757; on a steady solver, in ITERATION COUNT). brae "
            "interpolates it on U under simpleFoam, pimpleFoam, rhoSimpleFoam and interFoam only, and holds "
            "one directory exactly elsewhere: refused. Keep a single time directory.");
    // OF FATALS when the run time is below the smallest sample time (instant::findRange ->
    // MappedFile.C:593-604); brae used to run silently there. The field's own time dir is t0.
    {
        double t0 = 0.0; bool haveT0 = false;
        try { t0 = std::stod(timeP.substr(timeP.rfind('/') + 1)); haveT0 = true; } catch (...) {}
        if (haveT0 && t0 < bestT - 1e-12)
            throw std::runtime_error(
                "brae: timeVaryingMappedFixedValue on patch '" + patchName + "': the run time " +
                std::to_string(t0) + " is below the boundaryData sample time " + best +
                ". OpenFOAM fatals here (MappedFile.C:593-604); brae will not silently run before "
                "the table starts.");
    }
    // CONTROL BRAE_CONTROL_TVM_POINTS_DEFAULT=1: the default file `points` whatever the entry names (the fail-proof of
    // tests/bc_rows/rows_map4.py's points row)
    static const bool pointsDefault = std::getenv("BRAE_CONTROL_TVM_POINTS_DEFAULT") != nullptr;
    p.mapPoints = readBoundaryDataList<vector>(bd + "/" + (pointsDefault ? std::string("points") : p.mapPointsName));
    p.mapValues = p.mapSetAverage ? readBoundaryDataList<T>(bd + "/" + best + "/" + field, p.mapAverage)
                                  : readBoundaryDataList<T>(bd + "/" + best + "/" + field);
    p.hasMapData = (p.mapPoints.size() == p.mapValues.size() && !p.mapPoints.empty());
    if (!p.mapTimes.empty())
    {
        try
        {
            p.mapStartTime = static_cast<scalar>(std::stod(timeP.substr(timeP.rfind('/') + 1)));
        }
        catch (...)
        {
            throw std::runtime_error("brae: timeVaryingMappedFixedValue on patch '" + patchName + "': the field's "
                                     "directory names no time, and the boundaryData table needs the start time.");
        }
    }
}

// One COMPONENT of a symmTensor field, as a scalar FieldData -- so a `sigma` read from 0/sigma can go
// through the ordinary scalar machinery (buildField, DeviceBoundary, the scalar transport) six times.
//
// The Maxwell tutorials use exactly three boundary kinds on sigma: fixedValue with a value, zeroGradient,
// and the constraint types (empty/symmetry/cyclic), which carry no value. Anything that DOES carry data
// this does not split is refused rather than silently dropped -- a fixedGradient sigma boundary quietly
// becoming zeroGradient is the class of bug that never shows up as an error.
inline FieldData<scalar> symmTensorComponent(const FieldData<symmTensor>& fd, int k)
{
    auto comp = [](const symmTensor& t, int i) -> scalar
    {
        switch (i)
        {
            case 0: return t.xx;
            case 1: return t.xy;
            case 2: return t.xz;
            case 3: return t.yy;
            case 4: return t.yz;
            default: return t.zz;
        }
    };
    FieldData<scalar> out;
    out.internalUniform      = fd.internalUniform;
    out.internalUniformValue = comp(fd.internalUniformValue, k);
    out.internalField.reserve(fd.internalField.size());
    for (const symmTensor& t : fd.internalField) out.internalField.push_back(comp(t, k));

    for (const PatchFieldData<symmTensor>& p : fd.boundary)
    {
        if (p.hasGradient || p.hasInletValue || p.hasRefValue || p.hasValueFraction || p.hasMapData
         || p.hasNormalRef || p.hasFlowRate || !p.unsupportedFunction1.empty()
         || p.hasMapOffset || !p.mapUnsupported.empty())
            throw std::runtime_error(
                "brae: sigma patch '" + p.name + "' is a '" + p.type + "', whose data brae does not know "
                "how to split into components. The Maxwell stress supports fixedValue, zeroGradient and "
                "the constraint types; anything else would be read and then dropped.");
        PatchFieldData<scalar> q;
        q.name         = p.name;
        q.pattern      = p.pattern;
        q.type         = p.type;
        q.hasValue     = p.hasValue;
        q.valueUniform = p.valueUniform;
        q.uniformValue = comp(p.uniformValue, k);
        q.hasUniformFn1   = p.hasUniformFn1;
        q.uniformFn1Value = comp(p.uniformFn1Value, k);
        q.values.reserve(p.values.size());
        for (const symmTensor& t : p.values) q.values.push_back(comp(t, k));
        out.boundary.push_back(std::move(q));
    }
    return out;
}

// A p0 table onto the patch data, from either spelling: the Function1 itself, and the constant slot
// seeded at t = 0 so a solver that never advances time still has a defined p0 rather than zero. p0 is a
// PRESSURE: scalar only -- the reader is templated on T, so guard rather than cast; a vector field has no
// p0 and must not silently get one.
template <typename T>
inline void setP0Table(PatchFieldData<T>& p, std::vector<std::pair<scalar, scalar>> pts)
{
    p.p0Function1 = Function1::table(std::move(pts));
    p.hasP0Function1 = true;
    if constexpr (std::is_same_v<T, scalar>)
    {
        p.inletUniformValue = p.p0Function1.value(0);
        p.inletUniform = true;
        p.hasInletValue = true;
    }
}

// CONTROL BRAE_CONTROL_P0_COEFFS_ALWAYS=1: p0Coeffs' table is p0 whatever p0's own form, as before
inline bool p0CoeffsAlways()
{
    static const bool on = [] {
        const bool c = std::getenv("BRAE_CONTROL_P0_COEFFS_ALWAYS") != nullptr;
        if (c)
        {
            std::printf("CONTROL BRAE_CONTROL_P0_COEFFS_ALWAYS INJECTED: p0Coeffs' table is read whatever p0's form; "
                        "this run's numbers are deliberately wrong\n");
            std::fflush(stdout);
        }
        return c;
    }();
    return on;
}

// CONTROL BRAE_CONTROL_P0_EARLIER_KEPT=1: a p0 written again keeps what the earlier p0 left, as before
inline bool p0EarlierKept()
{
    static const bool on = [] {
        const bool c = std::getenv("BRAE_CONTROL_P0_EARLIER_KEPT") != nullptr;
        if (c)
        {
            std::printf("CONTROL BRAE_CONTROL_P0_EARLIER_KEPT INJECTED: a p0 written twice keeps the earlier one's form "
                        "beside the later; this run's numbers are deliberately wrong\n");
            std::fflush(stdout);
        }
        return c;
    }();
    return on;
}

// A table Function1's list of (x y) pairs, `N ( ... )` or `( ... )` (ListIO.C), up to and including its ')'.
template <typename T>
inline void readFanCurveValues(TokenStream& ts, PatchFieldData<T>& p)
{
    if (isFoamNumber(ts.peek())) ts.next();   // a list size
    ts.expect("(");
    p.fanCurveValues.clear();
    while (!ts.eof() && ts.peek() != ")")
    {
        ts.expect("(");
        const scalar x = ts.nextScalar();
        const scalar y = ts.nextScalar();
        ts.expect(")");
        p.fanCurveValues.emplace_back(x, y);
    }
    ts.expect(")");
}

// fanPressure's curve dictionary, from after its '{' up to (not including) its '}': `type`, `file`, `values`,
// `outOfBounds`, `interpolationScheme` kept for the writer; anything else skipped. The driver reads the curve
// itself (fan_pressure.cuh); this only carries the entries through to the written field.
template <typename T>
inline void readFanCurveCoeffs(TokenStream& ts, PatchFieldData<T>& p)
{
    while (!ts.eof() && ts.peek() != "}")
    {
        const std::string ck = ts.next();
        if (ck == "type")
        {
            const std::string v = ts.next();
            if (p.fanCurveType.empty()) p.fanCurveType = v;
            ts.expect(";");
        }
        else if (ck == "file")
        {
            p.fanCurveFile = ts.next();   // the tokeniser strips the quotes; the writer puts them back
            ts.expect(";");
        }
        else if (ck == "values")
        {
            readFanCurveValues(ts, p);
            ts.expect(";");
        }
        else if (ck == "outOfBounds" || ck == "interpolationScheme")
        {
            (ck == "outOfBounds" ? p.fanCurveOutOfBounds : p.fanCurveInterpolation) = ts.next();
            ts.expect(";");
        }
        else
        {
            if (!skipToSemicolon(ts)) ts.expect(";");
        }
    }
}

// flowRateInletVelocity's flow rate given as a Function1 DICTIONARY, `{ type <t>; ... }` -- Function1New.C
// :47-67 reads `type` from it. Only `coded` is evaluated in this form, with the keys CodedFunction1.C
// reads: `name` (default the entry name, :147) and `code`; codeInclude, localCode, codeOptions and
// codeLibs are collected so CodedFunction1 can refuse them by name. Any other type is refused here.
inline Function1 readFlowRateFunction1Dict(
    TokenStream&       ts,
    const std::string& key,
    const std::string& patchName,
    const std::string& path)
{
    std::string type;
    CodedFunction1Spec spec;
    spec.name = key;
    while (ts.peek() != "}")
    {
        const std::string k = ts.next();
        if (k == "type")
        {
            type = ts.next();
            ts.expect(";");
        }
        else if (k == "name")
        {
            spec.name = ts.next();
            ts.expect(";");
        }
        else if (k == "code")
        {
            // The verbatim #{ ... #} token (foam_token_reader.cu, captureVerbatim); a quoted string is a
            // legal `code` in OpenFOAM too and reaches here as one token.
            const std::string tok = ts.next();
            if (!ts.verbatim(tok, spec.code)) spec.code = tok;
            ts.expect(";");
        }
        else if (k == "codeInclude" || k == "localCode" || k == "codeOptions" || k == "codeLibs")
        {
            spec.unsupportedKeys += (spec.unsupportedKeys.empty() ? "`" : ", `") + k + "`";
            skipToSemicolon(ts);
            if (ts.peek() == ";") ts.next();
        }
        else
        {
            skipToSemicolon(ts);
            if (ts.peek() == ";") ts.next();
        }
    }
    ts.expect("}");
    if (type != "coded")
        throw std::runtime_error(
            "brae: flowRateInletVelocity '" + key + "' on patch " + patchName + " is a `" +
            (type.empty() ? std::string("<no type>") : type) + "` Function1. brae evaluates `constant <value>`, "
            "a bare value and `{ type coded; }` there; refusing rather than approximating any other.");
    spec.origin = path + ": patch '" + patchName + "', " + key;
    // OpenFOAM writes its dynamicCode/ into the case (<case>/<time>/U -> <case>); brae keeps its own
    // beside it. BRAE_DYNAMIC_CODE_DIR overrides, for a case directory that is not writable.
    spec.codeDir = (std::filesystem::path(path).parent_path().parent_path() / "dynamicCode" / "brae").string();
    return Function1::coded(std::move(spec));
}

// A PatchFunction1 given as a dictionary, `{ type <t>; ... }`. Reads the WHOLE dictionary balanced and
// returns its `type`; for `type expression` (OF PatchFunction1Types::PatchExprField, PatchFunction1-
// Expression.C:45-57 and exprDriver::readDict) it fills the spec: `expression` (a #{ #} verbatim block
// or a quoted string), `variables` (a list of strings), and the `functions<scalar>`/`functions<vector>`
// sub-dictionaries -- their entry names, so a reference is refused by name, and their tokens, so the
// writer can echo them. The expression driver's own `debug*` switches are accepted and ignored (they
// only change what OpenFOAM prints); every other key is refused by name, because OpenFOAM would have
// read it as something (`searchFiles`, `lookuptables`, ...) and brae would not.
inline PatchExprSpec readPatchFunction1Dict(
    TokenStream&       ts,
    const std::string& key,
    const std::string& patchName,
    const std::string& path,
    std::string&       type)
{
    PatchExprSpec spec;
    spec.origin = path + ": patch '" + patchName + "', " + key;
    type.clear();
    while (ts.peek() != "}")
    {
        const std::string k = ts.next();
        if (k == "type")
        {
            type = ts.next();
            ts.expect(";");
        }
        else if (k == "expression")
        {
            const std::string tok = ts.next();
            if (!ts.verbatim(tok, spec.expression)) spec.expression = tok;
            ts.expect(";");
        }
        else if (k == "variables")
        {
            // `( "a = 1" "b = ..." )`; the tokenizer hands each quoted string back as one token.
            // OpenFOAM also accepts a single string here (readVariableStrings); both forms are read.
            const std::string open = ts.next();
            if (open == "(")
            {
                while (ts.peek() != ")") spec.variables.push_back(ts.next());
                ts.expect(")");
            }
            else
            {
                spec.variables.push_back(open);
            }
            ts.expect(";");
        }
        else if (k == "functions<scalar>" || k == "functions<vector>")
        {
            PatchExprSpec::FunctionDict fd;
            fd.key = k;
            ts.expect("{");
            int depth = 1;
            bool atEntryStart = true;   // depth-1 token that opens an entry is a name
            std::string pending;
            while (depth > 0)
            {
                const std::string t = ts.next();
                if (t == "{")
                {
                    if (depth == 1 && !pending.empty()) fd.names.push_back(pending);
                    ++depth;
                    atEntryStart = false;
                }
                else if (t == "}")
                {
                    --depth;
                    if (depth == 1) atEntryStart = true;
                    if (depth == 0) break;
                }
                else if (t == ";")
                {
                    if (depth == 1) atEntryStart = true;
                }
                else if (depth == 1 && atEntryStart)
                {
                    pending = t;
                    atEntryStart = false;
                }
                fd.tokens.push_back(t);
            }
            spec.functionDicts.push_back(std::move(fd));
        }
        else if (k == "debug" || k == "debug.driver" || k == "debug.parser" || k == "debug.scanner")
        {
            skipToSemicolon(ts);
            if (ts.peek() == ";") ts.next();
        }
        else
        {
            throw std::runtime_error(
                "brae: " + spec.origin + ": the PatchFunction1 dictionary carries `" + k + "`, which brae's "
                "`expression` reader does not carry (it reads type, expression, variables, "
                "functions<scalar>, functions<vector> and the debug switches). Refusing rather than "
                "reading past it.");
        }
    }
    ts.expect("}");
    return spec;
}

// A DimensionedField's values: V0, whose list is `value` at the top level and which has no boundaryField (fvMesh.C:306-325
// reads it). A uniform value is spread over nCells.
inline std::vector<scalar> readInternalScalarField(const std::string& path, std::size_t nCells)
{
    TokenStream ts(path, /*expandVars=*/true);
    bool uniform = false;
    scalar uniformValue = 0;
    std::vector<scalar> list;
    while (!ts.eof())
    {
        if (ts.next() == "value")
        {
            readUniformOrList(ts, uniform, uniformValue, list);
            ts.expect(";");
            if (uniform)
            {
                list.assign(nCells, uniformValue);
            }
            if (list.size() != nCells)
            {
                throw std::runtime_error("readInternalScalarField: " + path + " holds " + std::to_string(list.size())
                                         + " values for " + std::to_string(nCells) + " cells");
            }
            // BRAE_RENUMBER: the cells in the run's order
            cellsToRunOrder(list, path);
            return list;
        }
    }
    throw std::runtime_error("readInternalScalarField: " + path + " has no value entry");
}

// every Function1 table the patch carries takes its outOfBounds and interpolationScheme from where TableBase reads them:
// its <key>Coeffs dictionary when the patch has one, else the patch dictionary (Function1New.C:121-132, TableBase.C:
// 69-86). Before, an inline table's patch-level keys were skipped and the table ran clamped and linear (a table ending
// before the run did held its last value where `outOfBounds repeat` wraps the time back). CONTROL
// BRAE_CONTROL_TABLE_KEYS_IGNORED=1: every table clamped and linear, as before
template <typename T>
inline void applyTableKeys(
    PatchFieldData<T>& p,
    const std::string& path)
{
    static const bool ignored = std::getenv("BRAE_CONTROL_TABLE_KEYS_IGNORED") != nullptr;
    if (ignored)
    {
        return;
    }
    const auto keysFor = [&](const std::string& key)
    {
        const std::string from = p.tableCoeffsSeen.count(key) ? key : std::string();
        const auto it = p.tableKeyWords.find(from);
        const std::string oob = it == p.tableKeyWords.end() ? std::string() : it->second.first;
        const std::string interp = it == p.tableKeyWords.end() ? std::string() : it->second.second;
        return readTableKeys(oob, interp, "boundaryField/" + p.name + " `" + key + "` in " + path);
    };
    const auto apply = [&](Function1& f, const std::string& key)
    {
        if (std::string(f.typeName()) == "table")
        {
            f.setTableKeys(keysFor(key));
        }
    };
    if (p.hasP0Function1)
    {
        apply(p.p0Function1, "p0");
    }
    if (p.hasUniformValueTable)
    {
        apply(p.uniformValueTable, "uniformValue");
    }
    apply(p.rampFunction1, "ramp");
    apply(p.fanJumpTable, "jumpTable");
    apply(p.swirlRpm, "rpm");
    if (p.hasProfile && !p.profileIsPolynomial)
    {
        p.profileKeys = keysFor("profile");
    }
    for (auto& kv : p.geomF1)
    {
        apply(kv.second, kv.first);
    }
}

// The first word Function1<scalar>::New selects the type by for `key` in a patch dictionary (Function1New.C:46-99): the
// `type` of a dictionary entry, the first token of a primitive one when it is a word, "" for a value or when absent
inline std::string function1TypeWord(
    const FoamDict& e,
    const std::string& key)
{
    const function1Detail::LiteralEntry entry = function1Detail::literalEntry(e, key);
    if (const FoamDict* sd = entry.sub)
    {
        const std::vector<std::string>* t = function1Detail::literalLeaf(*sd, "type");
        return (t && !t->empty()) ? t->front() : std::string();
    }
    const std::vector<std::string>* v = entry.leaf;
    if (v && !v->empty() && function1Detail::isWordToken(v->front()))
    {
        return v->front();
    }
    return std::string();
}

// The Function1 types function1New builds (makeFunction1s.C's list less functionObjectValue, functionObjectTrigger and
// coded, which it refuses by name): a word naming one of these selects a form the shared parser reads
inline bool sharedFunction1Type(
    const std::string& w)
{
    static const std::set<std::string> types = {
        "constant", "uniform", "zero", "one", "none", "table", "tableFile", "csvFile", "polynomial", "sine", "cosine",
        "square", "scale", "inputValueMapper", "linearRamp", "quadraticRamp", "halfCosineRamp", "quarterSineRamp",
        "quarterCosineRamp", "step"};
    return types.count(w) > 0;
}

// Function1 entries the token reader above leaves to the shared parser: every form of a fan's or fanPressure's rpm and
// dm, of swirlInletVelocity's, cylindricalInletVelocity's and swirlFlowRateInletVelocity's Function1s (geomF1Unparsed)
// and of swirlFanVelocity's rpm; and, on a scalar field, uniformFixedValue's uniformValue (a PatchFunction1 whose
// Function1 types are wrapped as UniformValueField, which builds Function1<Type>::New(entryName, coeffs, type):
// UniformValueField.C:36-54, PatchFunction1New.C:36-160), uniformTotalPressure's p0 and the normal conditions' ramp in
// any form the token reader names unsupported. Each is read from the patch's own dictionary by function1New
// (function1_new.cuh) the way Function1<scalar>::New reads it, and handed to the slot the drivers already evaluate at
// every update for an inline table (uniformValueTable with the "table" mark, p0Function1, rampFunction1 with the
// "ramp" mark), so a driver that runs a table runs every form and one that refuses a table refuses every form. A coded
// entry stays where it was (its own readers and refusals). The dictionary is read again from the field file, as the
// writer's echoes read it.
template <typename T>
inline void resolveFunction1Forms(
    PatchFieldData<T>& p,
    const std::string& path)
{
    bool any = p.swirlRpmGeneral;
    for (const auto& kv : p.geomF1Unparsed)
    {
        any = any || kv.second != "coded";
    }
    const bool scalarField = std::is_same_v<T, scalar>;
    const bool uvCandidate = scalarField && p.type == "uniformFixedValue" && !p.hasUniformValueTable
                             && !p.hasUniformFn1 && !p.hasPatchExpr && !p.unsupportedFunction1.empty();
    const bool p0Candidate = scalarField && p.type == "uniformTotalPressure" && !p.hasP0Function1
                             && !p.unsupportedFunction1.empty();
    const bool rampCandidate = (p.type == "surfaceNormalFixedValue" || p.type == "uniformNormalFixedValue")
                               && !p.hasRamp && p.unsupportedFunction1.rfind("ramp", 0) == 0;
    // fan's (and uniformJump's) jumpTable in a form the token reader names in fanUnsupported: a dictionary entry, a
    // file table, `jumpTable <type>;` with jumpTableCoeffs (fanFvPatchField.C:111-115 builds it with Function1::New)
    const bool jumpCandidate = (p.type == "fan" || p.type == "uniformJump" || p.type == "uniformJumpAMI")
                               && !p.hasFanJumpTable && p.fanUnsupported.rfind("`jumpTable", 0) == 0;
    any = any || uvCandidate || p0Candidate || rampCandidate || jumpCandidate;
    if (!any)
    {
        return;
    }
    const FoamDict file = readDict(path);
    const FoamDict* bf = file.subDict("boundaryField");
    const FoamDict* e = bf ? bf->subDict(p.name) : nullptr;
    if (!e)
    {
        throw std::runtime_error("brae: boundaryField/" + p.name + " in " + path + ": the entry could not be read again "
                                 "for its Function1s");
    }
    Function1Context ctx;
    ctx.who = "boundaryField/" + p.name + " in " + path + ": ";
    ctx.caseDir = std::filesystem::path(path).parent_path().parent_path().string();
    const auto general = [&](const std::string& key) -> bool
    {
        if (function1TypeWord(*e, key) == "coded")
        {
            return false;
        }
        return true;
    };
    for (auto it = p.geomF1Unparsed.begin(); it != p.geomF1Unparsed.end();)
    {
        if (!general(it->first))
        {
            ++it;
            continue;
        }
        p.geomF1[it->first] = Function1::general(function1New<scalar>(it->first, *e, ctx, true));
        it = p.geomF1Unparsed.erase(it);
    }
    if (p.swirlRpmGeneral && general("rpm"))
    {
        p.swirlRpm = Function1::general(function1New<scalar>("rpm", *e, ctx, true));
        p.hasSwirlRpm = true;
        p.swirlRpmGeneral = false;
    }
    else if (p.swirlRpmGeneral)
    {
        p.swirlUnsupported = "`rpm coded`, a coded Function1, which this condition does not compile";
    }
    if (uvCandidate && sharedFunction1Type(function1TypeWord(*e, "uniformValue")))
    {
        p.uniformValueTable = Function1::general(function1New<scalar>("uniformValue", *e, ctx, true));
        p.hasUniformValueTable = true;
        // the mark the drivers clear where they evaluate uniformValueTable at every update
        p.unsupportedFunction1 = "table";
    }
    if (p0Candidate && sharedFunction1Type(function1TypeWord(*e, "p0")))
    {
        p.p0Function1 = Function1::general(function1New<scalar>("p0", *e, ctx, true));
        p.hasP0Function1 = true;
        if constexpr (std::is_same_v<T, scalar>)
        {
            // as setP0Table seeds it: the constant slot at t = 0 until a driver evaluates p0 at its time
            p.inletUniformValue = p.p0Function1.value(0);
            p.inletUniform = true;
            p.hasInletValue = true;
        }
        p.unsupportedFunction1.clear();
    }
    if (jumpCandidate && sharedFunction1Type(function1TypeWord(*e, "jumpTable")))
    {
        p.fanJumpTable = Function1::general(function1New<scalar>("jumpTable", *e, ctx, true));
        p.hasFanJumpTable = true;
        p.fanUnsupported.clear();
    }
    if (rampCandidate && sharedFunction1Type(function1TypeWord(*e, "ramp")))
    {
        p.rampFunction1 = Function1::general(function1New<scalar>("ramp", *e, ctx, true));
        p.hasRamp = true;
        // the mark the drivers clear where they apply the ramp at every update
        p.unsupportedFunction1 = "ramp";
    }
}

// One patch entry of a boundaryField, `{ ... }`, read into p (whose name and sourcePath the caller sets): every key the
// conditions brae ports read, then the checks that need the whole entry. Its own function so that a sub-dictionary
// holding a whole condition -- freestream's `freestreamBC` (freestreamFvPatchField.C:75-77, fvPatchField::New on
// dict.subDict("freestreamBC")) -- is read by the same code as a patch's own entry.
// the `;` after a patch's `type` or `patchType` word: OpenFOAM's get<word> stops on any token before it with its own
// message (checkITstream, dictionary.C:257-298; fvPatchFieldNew.C). The word read's control
// (BRAE_CONTROL_DICT_WORD_EXCESS_TOKENS_READ) leaves the tokenizer's own stop on them
inline void patchWordEnd(TokenStream& ts, const std::string& key, const std::string& word)
{
    if (ts.peek() == ";" || FoamDict::wordExcessTokensRead())
    {
        ts.expect(";");
        return;
    }
    std::vector<std::string> v{word};
    while (!ts.eof() && ts.peek() != ";" && ts.peek() != "}")
    {
        v.push_back(ts.next());
    }
    FoamDict::excessTokensStop(key, v, 0);
}

template <typename T>
inline void readPatchEntry(
    TokenStream& ts,
    const FieldData<T>& fd,
    const std::string& path,
    PatchFieldData<T>& p)
{
    ts.expect("{");
    // what the last p0 entry set: its unevaluated form's mark, and whether it read a table inline
    std::string p0Mark;
    bool p0Inline = false;
    // beside p0Coeffs, a p0 led by a word is built from p0Coeffs alone, a number is a constant (Function1New.C:76-128)
    std::vector<std::pair<scalar, scalar>> p0CoeffsPts;
    bool p0CoeffsHave = false;
    bool p0TableWord = false;
    bool p0ConstWord = false;
    while (ts.peek() != "}")
    {
        const std::string key = ts.next();
        if (key == ";") continue;                // stray ';' left by a subdict-macro ($intakeType1;) expansion
        if (key == "type")
        {
            p.type = ts.next();
            p.fileType = p.type;
            patchWordEnd(ts, key, p.type);
            if (p.type.rfind("atmBoundaryLayer", 0) == 0) p.hasABL = true;
        }
        // swirlFanVelocity's own entries and fixedJump's vector `jump` (readSwirlFanEntry), taken before the
        // generic branches below read `p`, `rho` or `jump` as another condition's
        else if (p.type == "swirlFanVelocity"
                 && (key == "p" || key == "phi" || key == "rho" || key == "origin" || key == "rpm"
                     || key == "fanEff" || key == "rEff" || key == "rInner" || key == "rOuter"
                     || key == "useRealRadius" || key == "jump" || key == "relax" || key == "jump0"
                     || key == "minJump"))
        {
            readSwirlFanEntry(ts, key, p);
        }
        // atmBoundaryLayerInlet* params (from the case's include/ABLConditions, #include-expanded). z0-specific
        // keys parse always; the generic-named ones (d/kappa/Cmu) only when this is an ABL entry.
        else if (key == "Uref")
        {
            p.hasAblUref = true;
            if (takeConstantFunction1(ts, p.unsupportedFunction1, key))
            {
                p.ablUref = ts.nextScalar();
                ts.expect(";");
            }
        }
        else if (key == "Zref")
        {
            p.hasAblZref = true;
            if (takeConstantFunction1(ts, p.unsupportedFunction1, key))
            {
                p.ablZref = ts.nextScalar();
                ts.expect(";");
            }
        }
        else if (key == "z0" && ts.peek() == "nonuniform")
        {
            // ConstantField's nonuniform list (PatchFunction1New.C:93-108, Field.C:213-268)
            p.hasAblZ0 = true;
            ts.next();
            ts.next();   // List<scalar>
            const label n = ts.nextLabel();
            ts.expect("(");
            p.ablZ0Values.resize(static_cast<std::size_t>(n));
            for (label i = 0; i < n; ++i)
            {
                p.ablZ0Values[static_cast<std::size_t>(i)] = ts.nextScalar();
            }
            ts.expect(")");
            ts.expect(";");
            p.hasAblZ0Values = true;
            p.unsupportedFunction1 = "z0 nonuniform";
        }
        else if (key == "z0" && ts.peek() == "table")
        {
            // UniformValueField over Table: inline points, or `table;` with the points in z0Coeffs (Table.C:103-124)
            p.hasAblZ0 = true;
            ts.next();
            p.unsupportedFunction1 = "z0 table";
            if (ts.peek() == ";")
            {
                ts.next();
                p.ablZ0TablePending = true;
            }
            else
            {
                p.ablZ0Table = Function1::table(readScalarTablePoints(ts));
                p.hasAblZ0Table = true;
                ts.expect(";");
            }
        }
        else if (key == "z0Coeffs" && p.ablZ0TablePending)
        {
            // TableBase's entries: outOfBounds clamp and interpolationScheme linear, its defaults (TableBase.C:68-86), which
            // Function1::table runs. Any other entry is named and refused: another bounding or scheme, Table's `file`, and
            // PatchFunction1's coordinateSystem and scale1-3, which this dictionary would carry (coordinateScaling.C:40-62)
            ts.expect("{");
            while (ts.peek() != "}")
            {
                const std::string k = ts.next();
                if (k == "values")
                {
                    p.ablZ0Table = Function1::table(readScalarTablePoints(ts));
                    p.hasAblZ0Table = true;
                    ts.expect(";");
                }
                else if ((k == "outOfBounds" && ts.peek() == "clamp")
                         || (k == "interpolationScheme" && ts.peek() == "linear"))
                {
                    ts.next();
                    ts.expect(";");
                }
                else
                {
                    p.unsupportedFunction1 = "z0 table with " + k;
                    if (ts.peek() == "{")
                    {
                        ts.next();
                        skipToSemicolon(ts, 1);
                    }
                    else
                    {
                        skipToSemicolon(ts);
                        ts.expect(";");
                    }
                }
            }
            ts.expect("}");
            p.ablZ0TablePending = false;
        }
        else if (key == "z0")
        {
            p.hasAblZ0 = true;
            if (takeConstantFunction1(ts, p.unsupportedFunction1, key))
            {
                p.ablZ0 = ts.nextScalar();
                ts.expect(";");
            }
        }
        else if (key == "initABL")
        {
            const std::string v = ts.next();
            p.ablInit = ofSwitchToken(ts, v, "initABL");
            ts.expect(";");
        }
        else if (key == "boundNut")   // atmNutkWallFunction: clamp nut>=0 (true/false)
        {
            const std::string v = ts.next();
            p.atmBoundNut = ofSwitchToken(ts, v, "boundNut");
            p.hasAtmBoundNut = true;
            ts.expect(";");
        }
        else if (key == "lowReCorrection")   // epsilonWallFunction: resolved-sublayer branch
        {
            const std::string v = ts.next();
            p.epsLowRe = ofSwitchToken(ts, v, "lowReCorrection");
            ts.expect(";");
        }
        else if (key == "flowDir" || key == "zDir")
        {
            if (key == "flowDir") p.hasAblFlowDir = true;
            else p.hasAblZDir = true;
            if (takeConstantFunction1(ts, p.unsupportedFunction1, key))
            {
                ts.expect("(");
                const vector v{ts.nextScalar(), ts.nextScalar(), ts.nextScalar()};
                ts.expect(")");
                ts.expect(";");
                if (key == "flowDir") p.ablFlowDir = v;
                else p.ablZDir = v;
            }
        }
        else if (key == "d" && p.hasABL)
        {
            p.hasAblD = true;
            if (takeConstantFunction1(ts, p.unsupportedFunction1, key))
            {
                p.ablD = ts.nextScalar();
                ts.expect(";");
            }
        }
        else if ((key == "C1" || key == "C2") && p.hasABL)
        {
            // GATED on hasABL: bare C1/C2 are also kEpsilon coefficient names, and an
            // ungated parse would swallow an unrelated entry that today skips harmlessly.
            const scalar v = ts.nextScalar();
            if (key == "C1") p.ablC1 = v;
            else             p.ablC2 = v;
            ts.expect(";");
        }
        else if (key == "theta0")
        {
            p.contactTheta0 = ts.nextScalar();
            ts.expect(";");
        }
        else if (key == "limit")
        {
            p.contactLimit = ts.next();
            ts.expect(";");
        }
        else if ((key == "kappa" || key == "Cmu") && p.hasABL)
        {
            const scalar v = ts.nextScalar();
            ts.expect(";");
            if (key == "kappa") p.ablKappa = v;
            else p.ablCmu = v;
        }
        else if ((key == "kappa" || key == "Cmu" || key == "E" || key == "beta1") && !p.hasABL)
        {
            // A wall function's own coefficients (see PatchFieldData). Stored on every
            // non-ABL entry that carries them; whether the entry IS a wall function is
            // decided at the end of the patch, once its type is known, because the keys
            // may precede `type` in the file. `Cmu` is ALSO the turbulent mixing-length
            // inlet's own entry (PatchFieldData::Cmu, the branch further down that this
            // one shadows): it is recorded in both slots and the consumer picks -- the
            // first version kept it here only, and `Cmu 0` on a dissipation inlet went
            // unrefused (rho_turbinlet_cmu_vs_openfoam caught it).
            const scalar v = ts.nextScalar();
            ts.expect(";");
            if      (key == "kappa") { p.wfKappa = v; p.hasWfKappa = true; }
            else if (key == "Cmu")   { p.wfCmu   = v; p.hasWfCmu   = true; p.Cmu = v; }
            else if (key == "beta1") { p.wfBeta1 = v; p.hasWfBeta1 = true; }
            else                     { p.wfE     = v; p.hasWfE     = true; }
        }
        else if (key == "blending")
        {
            p.wfBlending = ts.next();
            ts.expect(";");
        }
        // nutUSpaldingWallFunction's `tolerance` and `maxIter` (PatchFieldData::nutTolerance). maxIter is a label in
        // OpenFOAM: a value that is not a whole number is refused, as readLabel refuses it
        else if ((key == "tolerance" || key == "maxIter") && isFoamNumber(ts.peek()))
        {
            const scalar v = ts.nextScalar();
            ts.expect(";");
            if (key == "tolerance")
            {
                p.nutTolerance = v;
                p.hasNutTolerance = true;
            }
            else
            {
                if (v != std::floor(v) || v < 0)
                    throw std::runtime_error("brae: patch '" + p.name + "': maxIter " + std::to_string(v) + " is not a label");
                p.nutMaxIter = static_cast<label>(v);
            }
        }
        // The binomial exponent. Gated on the value being a NUMBER because `n` is also a
        // vector entry elsewhere in a boundary dictionary (fixedNormalSlip's normal, for
        // one), and those must keep falling through to the unhandled-key skip.
        else if (key == "n" && isFoamNumber(ts.peek()))
        {
            p.wfBlendN = ts.nextScalar();
            p.hasWfBlendN = true;
            ts.expect(";");
        }
        // `ramp` multiplies the normal-velocity BCs' value by a Function1 of time every
        // updateCoeffs (surfaceNormalFixedValueFvPatchVectorField.C:63-65). The forms brae
        // evaluates -- `table ((t v) ...)` (linear, clamped), `constant v`, a bare number, and
        // OpenFOAM's written `ramp table;` + rampCoeffs -- are parsed into rampFunction1 and
        // MARKED "ramp": the factory refuses the patch by name unless the driver applies the
        // ramp per step and clears the mark (gpuSimpleFoam). Any other form is marked by its
        // name and refused everywhere.
        else if (key == "ramp" && (p.type == "surfaceNormalFixedValue"
                                || p.type == "uniformNormalFixedValue"))
        {
            const std::string m = ts.peek();
            if (m == "table")
            {
                ts.next();
                if (ts.peek() == ";")
                {
                    ts.expect(";");
                    if (!p.hasRamp) p.unsupportedFunction1 = "ramp table (no rampCoeffs entry)";
                }
                else
                {
                    ts.expect("(");
                    std::vector<std::pair<scalar, scalar>> pts;
                    while (!ts.eof() && ts.peek() != ")")
                    {
                        ts.expect("(");
                        const scalar tt = ts.nextScalar();
                        const scalar vv = ts.nextScalar();
                        ts.expect(")");
                        pts.emplace_back(tt, vv);
                    }
                    ts.expect(")");
                    ts.expect(";");
                    p.rampFunction1 = Function1::table(std::move(pts));
                    p.hasRamp = true;
                    p.unsupportedFunction1 = "ramp";
                }
            }
            else if (m == "constant" || isFoamNumber(m))
            {
                if (m == "constant") ts.next();
                const scalar v = ts.nextScalar();
                ts.expect(";");
                p.rampFunction1 = Function1::constant(v);
                p.hasRamp = true;
                p.unsupportedFunction1 = "ramp";
            }
            else
            {
                // a sine, a square, a dictionary-form Function1, ...: named, and its value skipped whole (a
                // dictionary carries no ';' after its '}')
                p.unsupportedFunction1 = (m == "{") ? std::string("ramp (a dictionary Function1)") : "ramp " + m;
                if (!skipToSemicolon(ts, 0))
                {
                    ts.expect(";");
                }
            }
        }
        else if (key == "rampCoeffs" && (p.type == "surfaceNormalFixedValue"
                                      || p.type == "uniformNormalFixedValue"))
        {
            p.tableCoeffsSeen.insert("ramp");
            // the written table (TableBase::writeEntries), read as the p0Coeffs entry is: `values`,
            // and interpolationScheme/outOfBounds only at their defaults (linear, clamp)
            ts.expect("{");
            std::vector<std::pair<scalar, scalar>> pts;
            bool haveValues = false;
            std::string bad;
            while (!ts.eof() && ts.peek() != "}")
            {
                const std::string ck = ts.next();
                if (ck == "values")
                {
                    if (isFoamNumber(ts.peek())) ts.next();
                    ts.expect("(");
                    while (!ts.eof() && ts.peek() != ")")
                    {
                        ts.expect("(");
                        const scalar tt = ts.nextScalar();
                        const scalar vv = ts.nextScalar();
                        ts.expect(")");
                        pts.emplace_back(tt, vv);
                    }
                    ts.expect(")");
                    ts.expect(";");
                    haveValues = true;
                }
                else if (ck == "interpolationScheme" || ck == "outOfBounds")
                {
                    // TableBase reads both here (TableBase.C:69-86); applyTableKeys hands them to the ramp's table
                    const std::string v = ts.next();
                    ts.expect(";");
                    (ck == "outOfBounds" ? p.tableKeyWords["ramp"].first : p.tableKeyWords["ramp"].second) = v;
                }
                else
                {
                    if (!skipToSemicolon(ts)) ts.expect(";");
                }
            }
            ts.expect("}");
            if (!bad.empty())
            {
                p.unsupportedFunction1 = bad;
            }
            else if (haveValues && (p.unsupportedFunction1.empty()
                                 || p.unsupportedFunction1 == "ramp table (no rampCoeffs entry)"))
            {
                p.rampFunction1 = Function1::table(std::move(pts));
                p.hasRamp = true;
                p.unsupportedFunction1 = "ramp";
            }
        }
        // timeVaryingMappedFixedValue keys -- parsed where the STEADY scope can honour
        // them, marked for refusal where it cannot (the factory throws on mapUnsupported).
        else if (key == "mapMethod" && p.type == "timeVaryingMappedFixedValue")
        {
            const std::string mm = ts.next();
            if (mm == "nearest") p.mapMethodNearest = true;
            else if (mm.rfind("planar", 0) != 0)
                p.mapUnsupported = "mapMethod " + mm;   // OF fatals too (MappedFile.C:117-130)
            ts.expect(";");
        }
        else if (key == "offset" && p.type == "timeVaryingMappedFixedValue")
        {
            // A Function1 added AFTER mapping (MappedFile.C:743-747). Constant forms are
            // exact at steady; any other form (table, csvFile, ...) is refused by name.
            const std::string m0 = ts.peek();
            if (m0 == "constant" || m0 == "uniform" || m0 == "(" 
             || (!m0.empty() && m0.find_first_not_of("+-.0123456789eE") == std::string::npos))
            {
                if (m0 == "constant" || m0 == "uniform") ts.next();
                p.mapOffsetValue = readFoamValue<T>(ts);
                p.hasMapOffset = true;
            }
            else
            {
                p.mapUnsupported = "offset " + m0;
                skipToSemicolon(ts, 0);
            }
            ts.expect(";");
        }
        else if (key == "setAverage" && p.type == "timeVaryingMappedFixedValue")
        {
            // MappedFile.C:47 getOrDefault false; read with the values files' averages (readTimeVaryingMapped) and applied
            // by TimeVaryingMappedPatchField (MappedFile.C:697-740)
            const std::string v = ts.next();
            p.mapSetAverage = ofSwitchToken(ts, v, "setAverage");
            ts.expect(";");
        }
        else if (key == "perturb" && p.type == "timeVaryingMappedFixedValue")
        {
            // MappedFile.C:48; the planar mapping perturbs the points by it before triangulating
            // (pointToPointPlanarInterpolation.C:215-221), so it decides which triangle a face takes
            p.mapPerturb = ts.nextScalar();
            ts.expect(";");
        }
        else if (key == "filterRadius" && p.type == "timeVaryingMappedFixedValue")
        { p.mapFilterRadius = ts.nextScalar(); ts.expect(";"); }
        else if (key == "filterSweeps" && p.type == "timeVaryingMappedFixedValue")
        { p.mapFilterSweeps = ts.nextLabel(); ts.expect(";"); }
        else if (key == "points" && p.type == "timeVaryingMappedFixedValue" && ts.peek() != "(")
        {
            // MappedFile.C:50: a word, the points file's name in constant/boundaryData/<patch> (:497-503)
            std::string w = ts.next();
            if (w.size() >= 2 && w.front() == '"' && w.back() == '"')
            {
                w = w.substr(1, w.size() - 2);
            }
            p.mapPointsName = w;
            ts.expect(";");
        }
        else if ((key == "sampleFormat" || key == "sampleFile" || key == "coordinateSystem"
               || key == "scale1" || key == "scale2" || key == "scale3"
               || key == "points" || key == "fieldTable")
              && p.type == "timeVaryingMappedFixedValue")
        {
            // fieldTable is DEAD on this BC in v2412 (the 5-arg MappedFile ctor never
            // reads it) -- accepted and skipped; everything else here changes the mapping
            // in ways the steady scope does not implement.
            if (key != "fieldTable") p.mapUnsupported = key;
            skipToSemicolon(ts, 0);
            ts.expect(";");
        }
        // surfaceNormalFixedValue refValue / uniformNormalFixedValue uniformValue: SCALAR (U_b = refValue * n).
        else if ((key == "refValue" && p.type == "surfaceNormalFixedValue") ||
                 (key == "uniformValue" && p.type == "uniformNormalFixedValue"))
        {
            const std::string m = ts.next();     // uniform <s> | constant <s> | nonuniform List<scalar> | table(...)
            if (m == "uniform" || m == "constant")
            {
                p.normalRefUniform = true;
                p.normalRefUniformValue = ts.nextScalar();
                p.hasNormalRef = true;
            }
            else if (m == "nonuniform")
            {
                p.normalRefUniform = false;
                ts.next();
                const label n = ts.nextLabel();
                ts.expect("(");
                p.normalRefValues.resize(n);
                for (label i = 0; i < n; ++i)
                    p.normalRefValues[i] = ts.nextScalar();
                ts.expect(")");
                p.hasNormalRef = true;
            }
            else   // table/expression/... -- a Function1 brae cannot evaluate
            {
                // MARK it, so the factory refuses by name. This branch used to skip
                // silently ("ramp handles it"), which nothing did: the patch built with an
                // EMPTY value array and every face got U_b = 0*n -- a zero inlet where the
                // case prescribed a ramp.
                p.unsupportedFunction1 = (m == "(" ? "inline Function1" : m);
                skipToSemicolon(ts, m == "(" ? 1 : 0);
            }
            ts.expect(";");
        }
        else if (key == "inletValue"     // inletOutlet inflow value (may be $internalField)
              || key == "referenceField" // turbulentInlet's mean (a Field entry of the patch's size)
              || key == "outletValue")   // outletInlet OUTflow value -- the same slot, the
        {                                // opposite flux branch (see OutletInletPatchField)
            readValueOrInternal(ts, fd, p.inletUniform, p.inletUniformValue, p.inletValues);
            p.hasInletValue = true;
            p.inletKey = key;
            ts.expect(";");
        }
        else if (key == "p0")   // totalPressure reference p0 (reuse the inletValue slot)
        {
            // one p0, the one written last (dictionary.C:641-670): what an earlier p0 left goes
            if (p.hasP0 && !p0EarlierKept())
            {
                if (!p0Mark.empty() && p.unsupportedFunction1 == p0Mark)
                {
                    p.unsupportedFunction1.clear();
                }
                if (p0Inline)
                {
                    p.p0Function1 = Function1();
                    p.hasP0Function1 = false;
                }
                if (p.totalRefKey == "p0")
                {
                    p.totalRefKey.clear();
                }
            }
            p0Mark.clear();
            p0Inline = false;
            p0TableWord = false;
            p0ConstWord = false;
            p.hasP0 = true;
            // p0 is a Function1 on uniformTotalPressure: it may be `table (...)`,
            // `polynomial`, `csvFile`, an expression -- not just a field value.
            // readValueOrInternal only knows uniform/nonuniform, so a table made the
            // TOKENISER fail mid-parse ("expected '(' got '0'", pimpleFoam/RAS/TJunction).
            // That is a raw parser error where this codebase's rule is that unsupported
            // input is NAMED. Record it and let the dispatch refuse by name instead.
            const std::string m = ts.peek();
            if (m == "uniform" || m == "nonuniform")
            {
                p0ConstWord = m == "uniform";
                readValueOrInternal(ts, fd, p.inletUniform, p.inletUniformValue, p.inletValues);
                p.hasInletValue = true;
                p.totalRefKey = "p0";
            }
            else if (m == "constant")
            {
                p0ConstWord = true;
                ts.next();
                p.inletUniformValue = readFoamValue<T>(ts);
                p.inletUniform = true;
                p.hasInletValue = true;
            }
            else if (isFoamNumber(m))
            {
                p.inletUniformValue = readBareFoamValue<T>(ts, ts.next());
                p.inletUniform = true;
                p.hasInletValue = true;
            }
            else if (m == "table")
            {
                // OF Function1 `table ((t v) (t v) ...)`: linear between entries, CLAMPed
                // outside (TableBase.C:76). pimpleFoam/RAS/TJunction ramps p0 this way.
                ts.next();                       // "table"
                if (ts.peek() == ";")
                {
                    // The form OpenFOAM WRITES (Function1::writeData, TableBase::writeEntries):
                    // `p0 table;` with the points in a `p0Coeffs { values ... }` entry that
                    // follows -- what every restart from OpenFOAM's own output carries. The
                    // reader expected `table (` here and fell over the ';' with a raw
                    // tokeniser error (queue item 20). Provisionally unsupported until the
                    // p0Coeffs entry below is parsed, so a `table;` with no coefficients is
                    // still refused by name rather than run at zero.
                    p0TableWord = true;
                    if (!p.hasP0Function1 || !p0CoeffsAlways())
                    {
                        p.unsupportedFunction1 = p0Mark = "table (no p0Coeffs entry)";
                    }
                }
                else
                {
                    ts.expect("(");
                    std::vector<std::pair<scalar, scalar>> pts;
                    while (!ts.eof() && ts.peek() != ")")
                    {
                        ts.expect("(");
                        const scalar tt = ts.nextScalar();
                        const scalar vv = ts.nextScalar();
                        ts.expect(")");
                        pts.emplace_back(tt, vv);
                    }
                    ts.expect(")");
                    setP0Table(p, std::move(pts));
                    p0Inline = true;
                    p0TableWord = true;
                }
            }
            else if (m == "{")
            {
                // a dictionary-form Function1, skipped whole (no ';' follows its '}'); resolveFunction1Forms reads it
                p.unsupportedFunction1 = p0Mark = "p0 (a dictionary Function1)";
                skipToSemicolon(ts, 0);
                if (ts.peek() == ";") ts.next();
                continue;
            }
            else
            {
                p.unsupportedFunction1 = p0Mark = m;
                ts.next();
                skipToSemicolon(ts, 0);
            }
            ts.expect(";");
        }
        else if (key == "p0Coeffs")   // the written table: `p0 table;` + this sub-dictionary
        {
            p.tableCoeffsSeen.insert("p0");
            // Function1New.C reads a table's coefficients from dict.optionalSubDict(name +
            // "Coeffs"): `values` (a List of (t v), written with its size), and optionally
            // `interpolationScheme` (linear is TableBase's default) and `outOfBounds`
            // (clamp is the default, TableBase.C:76). brae evaluates linear + clamp only, so
            // anything else is named and refused rather than run as the default.
            ts.expect("{");
            std::vector<std::pair<scalar, scalar>> pts;
            bool haveValues = false;
            std::string bad;
            while (!ts.eof() && ts.peek() != "}")
            {
                const std::string ck = ts.next();
                if (ck == "values")
                {
                    if (isFoamNumber(ts.peek())) ts.next();   // the list size OpenFOAM writes
                    ts.expect("(");
                    while (!ts.eof() && ts.peek() != ")")
                    {
                        ts.expect("(");
                        const scalar tt = ts.nextScalar();
                        const scalar vv = ts.nextScalar();
                        ts.expect(")");
                        pts.emplace_back(tt, vv);
                    }
                    ts.expect(")");
                    ts.expect(";");
                    haveValues = true;
                }
                else if (ck == "interpolationScheme" || ck == "outOfBounds")
                {
                    // TableBase reads both here (TableBase.C:69-86); applyTableKeys hands them to p0's table
                    const std::string v = ts.next();
                    ts.expect(";");
                    (ck == "outOfBounds" ? p.tableKeyWords["p0"].first : p.tableKeyWords["p0"].second) = v;
                }
                else
                {
                    if (!skipToSemicolon(ts)) ts.expect(";");
                }
            }
            ts.expect("}");
            if (!bad.empty())
            {
                p.unsupportedFunction1 = bad;
            }
            else if (haveValues && p0CoeffsAlways())
            {
                if (p.unsupportedFunction1 == "table (no p0Coeffs entry)") p.unsupportedFunction1.clear();
                setP0Table(p, std::move(pts));
            }
            else if (haveValues)
            {
                p0CoeffsPts = std::move(pts);
                p0CoeffsHave = true;
            }
        }
        // THE GENERIC FAMILY's own keys (U14; PatchFieldData::genericType), read once the entry's type is
        // known: every case, and OpenFOAM's own write(), puts `type` first. finishGenericEntry refuses a
        // uniformMixed whose uniformValue came before it
        else if (key == "uniformGradient" && (p.type == "uniformFixedGradient" || p.type == "uniformMixed"))
        {
            if (readGenericConstant(ts, key, true, p.gradientUniform, p.gradientUniformValue,
                                    p.gradientValues, p.unsupportedFunction1))
            {
                p.hasGradient = true;
                p.hasUmGradient = true;
                ts.expect(";");
            }
        }
        else if (key == "uniformValue" && p.type == "uniformMixed")
        {
            if (readGenericConstant(ts, key, true, p.refValueUniform, p.refValueUniformValue, p.refValues,
                                    p.unsupportedFunction1))
            {
                p.hasUmValue = true;
                ts.expect(";");
            }
        }
        else if (key == "uniformValueFraction" && p.type == "uniformMixed")
        {
            if (readGenericConstant(ts, key, true, p.vfUniform, p.vfUniformValue, p.vfValues,
                                    p.unsupportedFunction1))
            {
                p.hasUmFraction = true;
                ts.expect(";");
            }
        }
        else if (key == "uniformInletValue" && p.type == "uniformInletOutlet")
        {
            // a Function1 (uniformInletOutletFvPatchField.C:73-76): no `nonuniform` form
            if (readGenericConstant(ts, key, false, p.inletUniform, p.inletUniformValue, p.inletValues,
                                    p.unsupportedFunction1))
            {
                p.hasInletValue = true;
                ts.expect(";");
            }
        }
        else if (key == "scale" && p.type == "scaledFixedValue")
        {
            bool su = false;
            scalar sv = 0;
            std::vector<scalar> sl;
            if (readGenericConstant(ts, key, true, su, sv, sl, p.unsupportedFunction1))
            {
                if (su)
                {
                    p.scale = sv;
                    p.hasScale = true;
                }
                else if (p.unsupportedFunction1.empty())
                {
                    p.unsupportedFunction1 = "scale nonuniform";
                }
                ts.expect(";");
            }
        }
        else if (key == "refValue" && p.type == "scaledFixedValue" && ts.peek() == "{")
        {
            // the refValue condition's own dictionary (fvPatchField::New, scaledFixedValueFvPatchField.C
            // :66): its type and value; a plain fixedValue reads nothing else
            ts.expect("{");
            while (!ts.eof() && ts.peek() != "}")
            {
                const std::string rk = ts.next();
                if (rk == ";") continue;
                if (rk == "type")
                {
                    p.scaledRefType = ts.next();
                    ts.expect(";");
                }
                else if (rk == "value")
                {
                    readUniformOrList(ts, p.scaledRefUniform, p.scaledRefUniformValue, p.scaledRefValues);
                    p.hasScaledRef = true;
                    ts.expect(";");
                }
                else
                {
                    if (!skipToSemicolon(ts)) ts.expect(";");
                }
            }
            ts.expect("}");
        }
        else if (key == "profile" && p.type == "fixedProfile")
        {
            if (readProfileFunction1(ts, p)) ts.expect(";");
        }
        else if (key == "direction" && p.type == "fixedProfile")
        {
            p.profileDirection = readFoamValue<vector>(ts);
            p.hasProfileDirection = true;
            ts.expect(";");
        }
        else if (key == "origin" && p.type == "fixedProfile")
        {
            p.profileOrigin = ts.nextScalar();
            p.hasProfileOrigin = true;
            ts.expect(";");
        }
        else if (key == "uniformValue")   // uniformFixedValue: steady PatchFunction1 "constant <v>"
        {
            const std::string m = ts.next();     // "constant" | "uniform" | a BARE value
            if (m == "constant" || m == "uniform")
            {
                p.uniformValue = readFoamValue<T>(ts);
                p.valueUniform = true;
                p.hasValue = true;
                p.hasUniformFn1 = true;
                p.uniformFn1Value = p.uniformValue;
            }
            else if (m == "(" || isFoamNumber(m))
            {
                // Bare constant (see readBareFoamValue): OF's Function1 shorthand.
                p.uniformValue = readBareFoamValue<T>(ts, m);
                p.valueUniform = true;
                p.hasValue = true;
                p.hasUniformFn1 = true;
                p.uniformFn1Value = p.uniformValue;
            }
            else if (m == "{")
            {
                // A PatchFunction1 DICTIONARY: `{ type expression; ... }` is read for real
                // (readPatchFunction1Dict); any other type inside is named in
                // unsupportedFunction1 and refused at construction -- "a dictionary" is a
                // much worse error message than "table".
                std::string type;
                PatchExprSpec spec = readPatchFunction1Dict(ts, key, p.name, path, type);
                if (type == "expression")
                {
                    p.patchExpr    = std::move(spec);
                    p.hasPatchExpr = true;
                }
                else
                {
                    p.unsupportedFunction1 = type.empty() ? std::string("a dictionary with no type") : type;
                }
                // A dictionary value has no trailing ';' in OpenFOAM's syntax, but the tutorial
                // form `uniformValue { ... }` may be followed by one in a hand-written file.
                if (ts.peek() == ";") ts.next();
                continue;
            }
            else if (m == "table" && std::is_same_v<T, scalar> && ts.peek() == "(")
            {
                // OF Function1 `table ((t v) ...)` (TableBase.C, linear and clamped, as p0's above): the
                // points are kept (uniformValueTable) and the entry still named unsupported, so only a
                // driver that evaluates it per updateCoeffs clears the refusal
                ts.expect("(");
                std::vector<std::pair<scalar, scalar>> pts;
                while (!ts.eof() && ts.peek() != ")")
                {
                    ts.expect("(");
                    const scalar tt = ts.nextScalar();
                    const scalar vv = ts.nextScalar();
                    ts.expect(")");
                    pts.emplace_back(tt, vv);
                }
                ts.expect(")");
                p.uniformValueTable = Function1::table(std::move(pts));
                p.hasUniformValueTable = true;
                p.unsupportedFunction1 = m;
            }
            else   // table / polynomial / coded / csvFile ...: skip the entry, then REFUSE.
            {
                // Relying on "dispatch throws when there is no value" is not enough: a case
                // that overrides an earlier `type fixedValue; value uniform X;` still has
                // hasValue == true, so the Function1 silently degrades to the constant X.
                // squareBendLiq's T walls have exactly that shape (a `value uniform 350`
                // under an overriding uniformFixedValue); its `expression` is read above.
                p.unsupportedFunction1 = m;
                skipToSemicolon(ts, m == "(" ? 1 : 0);
            }
            ts.expect(";");
        }
        // rotatingWallVelocity (rotatingWallVelocityFvPatchVectorField.C:52-54): origin and axis
        // are points read with lookup, omega a Function1 of time -- read here as `constant
        // <value>` or a bare value; any other form is refused rather than frozen
        else if ((key == "origin" || key == "centre" || key == "axis")
                 && (p.type == "swirlInletVelocity" || p.type == "cylindricalInletVelocity"
                     || p.type == "swirlFlowRateInletVelocity"))
        {
            ts.expect("(");
            const vector v{ts.nextScalar(), ts.nextScalar(), ts.nextScalar()};
            ts.expect(")");
            ts.expect(";");
            if (key == "axis")
            {
                p.geomAxis = v;
                p.hasGeomAxis = true;
            }
            else
            {
                p.geomOrigin = v;
                p.hasGeomOrigin = true;
            }
        }
        else if (((key == "axialVelocity" || key == "radialVelocity" || key == "rpm"
                   || (key == "tangentialVelocity" && p.type == "swirlInletVelocity")
                   || (key == "flowRate" && p.type == "swirlFlowRateInletVelocity"))
                  && (p.type == "swirlInletVelocity" || p.type == "cylindricalInletVelocity"
                      || p.type == "swirlFlowRateInletVelocity"))
                 // ...and a fan's and a fanPressure's nonDimensional rpm and dm (fanFvPatchField.C:111-115,
                 // fanPressureFvPatchScalarField.C:109-113), unit VTP
                 || ((key == "rpm" || key == "dm") && (p.type == "fan" || p.type == "fanPressure")))
        {
            // Function1<scalar>::New's inline forms (Function1New.C): `constant <v>`, a bare value,
            // `table ((x y) ...)`, `polynomial ((c e) ...)`
            std::string w = ts.next();
            if (w == "constant")
            {
                w = ts.next();
            }
            if (isFoamNumber(w))
            {
                p.geomF1[key] = Function1::constant(foamReadScalar(w));
                ts.expect(";");
            }
            else if (w == "table" && ts.peek() == ";")
            {
                // `<key> table;` with its values in the sub-dictionary <key>Coeffs (Function1New.C:121-
                // 133), the form OpenFOAM writes every table in (Table.C:103-124): createBaffles' fan
                // patches carry it (unit VFUT). Read at <key>Coeffs below; refused by name if none follows
                ts.expect(";");
                p.geomF1Unparsed[key] = "table; (no " + key + "Coeffs entry)";
            }
            else if (w == "table" || w == "polynomial")
            {
                if (ts.peek() != "(")
                {
                    ts.next();   // a leading count
                }
                ts.expect("(");
                std::vector<std::pair<scalar, scalar>> pts;
                while (ts.peek() != ")")
                {
                    ts.expect("(");
                    const scalar a = ts.nextScalar();
                    const scalar b = ts.nextScalar();
                    ts.expect(")");
                    pts.emplace_back(a, b);
                }
                ts.expect(")");
                ts.expect(";");
                p.geomF1[key] = (w == "table") ? Function1::table(std::move(pts))
                                               : Function1::polynomial(std::move(pts));
            }
            else
            {
                p.geomF1Unparsed[key] = w;
                if (w == "{")
                {
                    // a dictionary form (`{ type coded; ... }`): balanced, no ';' follows
                    for (int depth = 1; depth > 0; )
                    {
                        const std::string t = ts.next();
                        if (t == "{") ++depth;
                        else if (t == "}") --depth;
                    }
                }
                else
                {
                    skipToSemicolon(ts);
                    ts.expect(";");
                }
            }
        }
        else if (key.size() > 6
                 && key.compare(key.size() - 6, 6, "Coeffs") == 0
                 && p.geomF1Unparsed.count(key.substr(0, key.size() - 6)) != 0
                 && p.geomF1Unparsed.at(key.substr(0, key.size() - 6))
                        == "table; (no " + key + " entry)"
                 && ts.peek() == "{")
        {
            // the coefficients of a `<key> table;` above: Table's dictionary form (Table.C:58-86), `file`
            // before `values`, and TableBase's interpolationScheme (linear by default) and outOfBounds
            // (clamp by default, TableBase.C:348-365). brae evaluates a values list, linear and clamped:
            // anything else is left unparsed, for the claim to refuse by name (unit VFUT)
            const std::string stem = key.substr(0, key.size() - 6);
            p.tableCoeffsSeen.insert(stem);
            ts.expect("{");
            std::vector<std::pair<scalar, scalar>> pts;
            bool haveValues = false;
            std::string bad;
            while (!ts.eof() && ts.peek() != "}")
            {
                const std::string ck = ts.next();
                if (ck == "values")
                {
                    if (isFoamNumber(ts.peek()))
                    {
                        ts.next();   // the list size OpenFOAM writes
                    }
                    ts.expect("(");
                    while (!ts.eof() && ts.peek() != ")")
                    {
                        ts.expect("(");
                        const scalar tt = ts.nextScalar();
                        const scalar vv = ts.nextScalar();
                        ts.expect(")");
                        pts.emplace_back(tt, vv);
                    }
                    ts.expect(")");
                    ts.expect(";");
                    haveValues = true;
                }
                else if (ck == "interpolationScheme" || ck == "outOfBounds")
                {
                    // TableBase reads both here (TableBase.C:69-86); applyTableKeys hands them to the table
                    const std::string v = ts.next();
                    ts.expect(";");
                    (ck == "outOfBounds" ? p.tableKeyWords[stem].first : p.tableKeyWords[stem].second) = v;
                }
                else
                {
                    bad = "table; with `" + ck + "` in " + key;
                    if (!skipToSemicolon(ts))
                    {
                        ts.expect(";");
                    }
                }
            }
            ts.expect("}");
            if (!bad.empty())
            {
                p.geomF1Unparsed[stem] = bad;
            }
            else if (haveValues)
            {
                p.geomF1Unparsed.erase(stem);
                p.geomF1[stem] = Function1::table(std::move(pts));
            }
        }
        else if ((key == "origin" || key == "axis") && p.type == "rotatingWallVelocity")
        {
            ts.expect("(");
            const vector v{ts.nextScalar(), ts.nextScalar(), ts.nextScalar()};
            ts.expect(")");
            ts.expect(";");
            if (key == "origin") p.rwOrigin = v;
            else p.rwAxis = v;
        }
        else if (key == "omega" && p.type == "rotatingWallVelocity")
        {
            std::string w = ts.next();
            if (w == "constant") w = ts.next();
            if (!isFoamNumber(w))
                throw std::runtime_error(
                    "brae: rotatingWallVelocity on patch " + p.name + " gives `omega` starting `" + w
                    + "`. It is a Function1 of time and brae reads `constant <value>` and a bare "
                    "value; refusing rather than holding a varying rate fixed.");
            p.rwOmega = foamReadScalar(w);
            p.hasRwOmega = true;
            ts.expect(";");
        }
        else if (key == "value")
        {
            readValueOrInternal(ts, fd, p.valueUniform, p.uniformValue, p.values);   // uniform/nonuniform/$internalField
            p.hasValue = true;
            ts.expect(";");
        }
        else if (key == "intensity")   // turbulentIntensityKineticEnergyInlet
        {
            p.intensity = ts.nextScalar();
            ts.expect(";");
        }
        // OF takes a Function1 here (flowRateInletVelocityFvPatchVectorField.C:71-83). "constant
        // <v>" and a bare "<v>" are the steady forms; `{ type coded; ... }` is OpenFOAM's
        // run-time-compiled one. Any other form is refused by name -- an inline `table (...)`
        // used to reach std::stod and die as "stod" instead.
        else if (key == "volumetricFlowRate" || key == "massFlowRate")
        {
            p.hasFlowRate = true;
            p.flowRateIsMass = (key == "massFlowRate");
            std::string w = ts.next();
            if (w == "{")
            {
                p.flowRateFunction1 = readFlowRateFunction1Dict(ts, key, p.name, path);
                p.flowRate = 0.0;   // no single number exists; flowRateValue() refuses on it
            }
            else
            {
                if (w == "constant") w = ts.next();
                if (!isFoamNumber(w))
                    throw std::runtime_error(
                        "brae: " + p.type + " '" + key + "' on patch " + p.name + " starts `" + w +
                        "`. brae evaluates `constant <value>`, a bare value and `{ type coded; }` there; "
                        "refusing rather than approximating any other Function1.");
                p.flowRate = foamReadScalar(w);
                p.flowRateFunction1 = Function1::constant(p.flowRate);
                ts.expect(";");
            }
        }
        else if (key == "flowRate")   // variableHeightFlowRateInletVelocity
        {
            std::string w = ts.next();
            if (w == "constant") w = ts.next();
            if (!isFoamNumber(w))
                throw std::runtime_error(
                    "brae: `flowRate` on patch " + p.name + " starts `" + w + "`. It is a "
                    "Function1 (variableHeightFlowRateInletVelocityFvPatchVectorField.C:57) and "
                    "brae reads `constant <value>` and a bare value there; refusing rather than "
                    "holding a time-varying rate fixed.");
            p.hasVhFlowRate = true;
            p.vhFlowRateFunction1 = Function1::constant(foamReadScalar(w));
            ts.expect(";");
        }
        else if (key == "Umean")      // outletPhaseMeanVelocity's target mean speed
        {
            p.hasOpmvUmean = true;
            p.opmvUmean = foamReadScalar(ts.next());
            ts.expect(";");
        }
        else if (key == "alpha")      // ...and the phase field it weights the inlet by
        {
            p.vhAlphaName = ts.next();
            ts.expect(";");
        }
        else if (key == "D" || key == "I")   // porousBafflePressure's two Function1s
        {
            std::string w = ts.next();
            if (w == "constant") w = ts.next();
            if (isFoamNumber(w))
            {
                if (key == "D")
                {
                    p.baffleD = foamReadScalar(w);
                    p.hasBaffleD = true;
                }
                else
                {
                    p.baffleI = foamReadScalar(w);
                    p.hasBaffleI = true;
                }
                ts.expect(";");
            }
            else
            {
                p.baffleUnsupported = "`" + key + " " + w + " ...`, a Function1 other than `constant`";
                if (!skipToSemicolon(ts)) ts.expect(";");
            }
        }
        else if (key == "length")
        {
            p.baffleLength = ts.nextScalar();
            p.hasBaffleLength = true;
            ts.expect(";");
        }
        else if (key == "uniformJump")
        {
            const std::string w = ts.next();
            p.uniformJump = ofSwitchToken(ts, w, "uniformJump");
            ts.expect(";");
        }
        else if (key == "jump")
        {
            std::string w = ts.next();
            if (w == "uniform" && ts.peek() == "(")
            {
                // a vector jump (fixedJump or swirlFanVelocity on U): named, refused where the patch is built
                p.baffleUnsupported = "a vector `jump`";
                if (!skipToSemicolon(ts)) ts.expect(";");
            }
            else if (w == "uniform")
            {
                p.jumpUniform = ts.nextScalar();
                p.hasJump = true;
                ts.expect(";");
            }
            else if (w == "nonuniform" && ts.peek() != "List<scalar>")
            {
                // a list of vectors (or of anything but scalars): named, refused where the patch is built
                p.baffleUnsupported = "a `jump` list of " + ts.peek();
                if (!skipToSemicolon(ts)) ts.expect(";");
            }
            else if (w == "nonuniform")
            {
                ts.next();
                const label n = ts.nextLabel();
                ts.expect("(");
                p.jumpValues.resize(static_cast<std::size_t>(n));
                for (label i = 0; i < n; ++i)
                {
                    p.jumpValues[static_cast<std::size_t>(i)] = ts.nextScalar();
                }
                ts.expect(")");
                p.jumpIsUniform = false;
                p.hasJump = true;
                ts.expect(";");
            }
            else
            {
                p.baffleUnsupported = "a `jump` that is neither `uniform <value>` nor a `nonuniform` list";
                if (!skipToSemicolon(ts)) ts.expect(";");
            }
        }
        else if (key == "jumpTable")   // fan's jump curve
        {
            std::string w = ts.next();
            if (w == "{")
            {
                p.fanUnsupported = "`jumpTable` given as a dictionary (a file table, say), which is not read";
                int depth = 1;
                while (depth > 0)
                {
                    const std::string t = ts.next();
                    depth += (t == "{") ? 1 : (t == "}") ? -1 : 0;
                }
            }
            // ...or as OpenFOAM writes a table (Function1::writeData, TableBase): `jumpTable table;` and the
            // points in a jumpTableCoeffs sub-dictionary (read below); until that is read the table is missing
            else if (w == "table" && ts.peek() == ";")
            {
                ts.expect(";");
                p.fanUnsupported = "`jumpTable table;` with no jumpTableCoeffs entry";
            }
            else if (w == "polynomial" || w == "table")
            {
                std::string q = ts.next();
                if (q != "(")
                {
                    ts.expect("(");   // a leading count
                }
                std::vector<std::pair<scalar, scalar>> pts;
                while (ts.peek() != ")")
                {
                    ts.expect("(");
                    const scalar a = ts.nextScalar();
                    const scalar b = ts.nextScalar();
                    ts.expect(")");
                    pts.emplace_back(a, b);
                }
                ts.expect(")");
                ts.expect(";");
                p.fanJumpTable = (w == "polynomial") ? Function1::polynomial(std::move(pts))
                                                     : Function1::table(std::move(pts));
                p.hasFanJumpTable = true;
            }
            else
            {
                if (w == "constant") w = ts.next();
                if (isFoamNumber(w))
                {
                    p.fanJumpTable = Function1::constant(foamReadScalar(w));
                    p.hasFanJumpTable = true;
                    ts.expect(";");
                }
                else
                {
                    p.fanUnsupported = "`jumpTable " + w + " ...`, a Function1 other than polynomial, an inline "
                                       "table or a constant";
                    if (!skipToSemicolon(ts)) ts.expect(";");
                }
            }
        }
        else if (key == "jumpTableCoeffs" && ts.peek() == "{")   // the written table, as p0Coeffs above
        {
            p.tableCoeffsSeen.insert("jumpTable");
            // `values` (a List of (t v), written with its size), and optionally interpolationScheme (linear,
            // TableBase's default) and outOfBounds (clamp, TableBase.C:76); anything else is named
            ts.expect("{");
            std::vector<std::pair<scalar, scalar>> pts;
            bool haveValues = false;
            std::string bad;
            while (!ts.eof() && ts.peek() != "}")
            {
                const std::string ck = ts.next();
                if (ck == "values")
                {
                    if (isFoamNumber(ts.peek()))
                    {
                        ts.next();   // the list size OpenFOAM writes
                    }
                    ts.expect("(");
                    while (!ts.eof() && ts.peek() != ")")
                    {
                        ts.expect("(");
                        const scalar tt = ts.nextScalar();
                        const scalar vv = ts.nextScalar();
                        ts.expect(")");
                        pts.emplace_back(tt, vv);
                    }
                    ts.expect(")");
                    ts.expect(";");
                    haveValues = true;
                }
                else if (ck == "interpolationScheme" || ck == "outOfBounds")
                {
                    // TableBase reads both here (TableBase.C:69-86); applyTableKeys hands them to the table
                    const std::string v = ts.next();
                    ts.expect(";");
                    (ck == "outOfBounds" ? p.tableKeyWords["jumpTable"].first : p.tableKeyWords["jumpTable"].second) = v;
                }
                else
                {
                    bad = "`jumpTableCoeffs` entry " + ck;
                    if (!skipToSemicolon(ts))
                    {
                        ts.expect(";");
                    }
                }
            }
            ts.expect("}");
            if (!bad.empty())
            {
                p.fanUnsupported = bad;
            }
            else if (haveValues)
            {
                if (p.fanUnsupported == "`jumpTable table;` with no jumpTableCoeffs entry")
                {
                    p.fanUnsupported.clear();
                }
                p.fanJumpTable = Function1::table(std::move(pts));
                p.hasFanJumpTable = true;
            }
        }
        else if (key == "mode")   // fan's operating mode
        {
            p.fanMode = ts.next();
            ts.expect(";");
        }
        else if (key == "nonDimensional")   // fan's older spelling of `mode nonDimensional`
        {
            const std::string w = ts.next();
            p.fanNonDimensional = ofSwitchToken(ts, w, "nonDimensional");
            ts.expect(";");
        }
        else if (key == "relax" || key == "minJump")   // fixedJump's own two
        {
            (key == "relax" ? p.hasJumpRelax : p.hasMinJump) = true;
            if (!skipToSemicolon(ts)) ts.expect(";");
        }
        else if (key == "alphaMin")    // the two permeable-wall conditions
        {
            p.alphaMin = ts.nextScalar();
            p.hasAlphaMin = true;
            ts.expect(";");
        }
        else if (key == "p")           // prghPermeableAlphaTotalPressure's reference pressure, a
        {                              // PatchFunction1, and prghPressure's and alphaFixedPressure's, a
                                       // scalarField (uniform or nonuniform only, Field.C:214-267)
            p.prghPForm = ts.peek();
            if (p.prghPForm == "nonuniform" && std::is_same<T, scalar>::value)
            {
                readUniformOrList(ts, p.prghPListUniform, p.prghPListUniformValue, p.prghPList);
                // prghPermeableAlphaTotalPressure's dispatch refuses this form, as before
                p.prghPUnsupported = "nonuniform";
                ts.expect(";");
            }
            else
            {
                std::string w = ts.next();
                if (w == "uniform" || w == "constant") w = ts.next();
                if (isFoamNumber(w))
                {
                    p.prghP = foamReadScalar(w);
                    p.hasPrghP = true;
                    ts.expect(";");
                }
                else
                {
                    // named by the dispatch, not died on here: skip the entry whole
                    p.prghPUnsupported = w;
                    int depth = (w == "{" || w == "(") ? 1 : 0;
                    while (!ts.eof() && !(depth == 0 && ts.peek() == ";"))
                    {
                        const std::string t = ts.next();
                        if (t == "{" || t == "(") ++depth;
                        else if (t == "}" || t == ")") --depth;
                        if (depth == 0 && (t == "}")) break;
                    }
                    if (!ts.eof() && ts.peek() == ";") ts.next();
                }
            }
        }
        else if (key == "lowerBound")  // variableHeightFlowRate
        {
            p.lowerBound = ts.nextScalar();
            p.hasLowerBound = true;
            ts.expect(";");
        }
        else if (key == "upperBound")
        {
            p.upperBound = ts.nextScalar();
            p.hasUpperBound = true;
            ts.expect(";");
        }
        else if (key == "rho")
        {
            p.flowRateRhoName = ts.next();
            ts.expect(";");
        }
        else if (key == "rhoInlet")
        {
            p.rhoInlet = ts.nextScalar();
            ts.expect(";");
        }
        else if (key == "rhoOutlet" && p.type == "flowRateOutletVelocity")
        {
            p.rhoOutlet = ts.nextScalar();
            ts.expect(";");
        }
        else if (key == "inletPatch" && p.type == "matchedFlowRateOutletVelocity")
        {
            p.inletPatchName = ts.next();
            ts.expect(";");
        }
        else if (key == "volumetric" && p.type == "matchedFlowRateOutletVelocity")
        {
            p.matchedVolumetric = ofSwitchToken(ts, ts.next(), "volumetric");
            ts.expect(";");
        }
        else if (key == "extrapolateProfile")
        {
            const std::string w = ts.next();
            p.extrapolateProfile = ofSwitchToken(ts, w, "extrapolateProfile");
            ts.expect(";");
        }
        else if (key == "phi")    // the flux a flux-conditional condition looks up, by NAME
        {
            p.phiName = ts.next();
            ts.expect(";");
        }
        else if (key == "psi")    // totalPressure: selects OF's isentropic branch when != none
        {
            p.psiName = ts.next();
            p.psiGiven = true;
            ts.expect(";");
        }
        else if (key == "gamma")   // totalPressure isentropic exponent
        {
            p.gammaTP = ts.nextScalar();
            p.gammaGiven = true;
            ts.expect(";");
        }
        else if (key == "advectiveSpeed")   // acousticWaveTransmissive's constant speed
        {
            p.advSpeed = ts.nextScalar();
            p.hasAdvSpeed = true;
            ts.expect(";");
        }
        else if (key == "fanCurve")   // fanPressure: `{ type ...; ... }`, or a type word + fanCurveCoeffs
        {
            if (ts.peek() == "{")
            {
                ts.expect("{");
                readFanCurveCoeffs(ts, p);
                ts.expect("}");
            }
            else
            {
                p.fanCurveType = ts.next();
                // THE INLINE FORM, `fanCurve table ((0 0) (0.01 20));`: Table.C:44-56 skips the
                // leading word and reads the list from the same entry. Expecting `;` after the
                // word stopped every solver's reader on it ("expected ';' got '('").
                if (p.fanCurveType == "table" && ts.peek() != ";")
                {
                    // beside fanCurveCoeffs the table is built on fanCurveCoeffs, the inline list unread
                    // (Function1New.C:123-132): one read before this keeps its values for the writer
                    const auto coeffsValues = p.fanCurveValues;
                    readFanCurveValues(ts, p);
                    if (p.tableCoeffsSeen.count("fanCurve")) p.fanCurveValues = coeffsValues;
                }
                // any other inline Function1 (`constant 20`, ...) is carried by its type alone;
                // the drivers read the curve themselves and refuse what they do not evaluate
                else if (ts.peek() != ";")
                {
                    skipToSemicolon(ts);   // stops at the entry's `;`, leaving it
                }
                ts.expect(";");
            }
        }
        else if (key == "fanCurveCoeffs" && ts.peek() == "{")
        {
            ts.expect("{");
            p.fanCurveValues.clear();   // an inline list read before it is not the table's (Function1New.C:123-132)
            readFanCurveCoeffs(ts, p);
            p.tableCoeffsSeen.insert("fanCurve");
            ts.expect("}");
        }
        else if (key == "direction" && ts.peek() != "(" && ts.peek() != "{")   // fanPressure: in | out
        {
            p.fanDirection = ts.next();
            ts.expect(";");
        }
        // totalTemperature's reference T0 (the inletValue slot, as p0), a field of a SCALAR T
        // (totalTemperatureFvPatchScalarField.C:81, T0_("T0", dict, p.size())). On another field's patch a `T0` is
        // another condition's own entry -- velocityFilmShell's film temperature, a scalar its liquidFilmModel reads
        // (liquidFilmModel.C:240) -- and is skipped with the rest: read as a vector it stopped pimpleFoam/laminar/
        // filmPanel0 and inclinedPlaneFilm on "TokenStream: expected '(' got '300'" before the condition was refused.
        else if (key == "T0" && std::is_same_v<T, scalar>)
        {
            readValueOrInternal(ts, fd, p.inletUniform, p.inletUniformValue, p.inletValues);
            p.hasInletValue = true;
            p.totalRefKey = "T0";
            ts.expect(";");
        }
        else if (key == "fieldInf")   // advective/waveTransmissive far-field value
        {
            // read as the field's Type: a scalar into both slots, a vector or tensor `( ... )` into
            // advFieldInfT. A `( ... )` on a scalar field is not a value OpenFOAM reads; it is skipped as
            // before, and the patch then has no fieldInf (the factory names what is missing)
            if constexpr (std::is_same_v<T, scalar>)
            {
                if (ts.peek() == "(")
                {
                    skipToSemicolon(ts);
                }
                else
                {
                    p.advFieldInf = ts.nextScalar();
                    p.advFieldInfT = p.advFieldInf;
                    p.hasAdvFieldInf = true;
                }
                ts.expect(";");
            }
            else
            {
                if (ts.peek() == "(")
                {
                    p.advFieldInfT = readFoamValue<T>(ts);
                    p.hasAdvFieldInf = true;
                    ts.expect(";");
                }
                else
                {
                    skipToSemicolon(ts);
                    ts.expect(";");
                }
            }
        }
        else if (key == "lInf")       // advective/waveTransmissive relaxation length
        {
            p.advLInf = ts.nextScalar();
            ts.expect(";");
        }
        else if (key == "field")      // advective/waveTransmissive: the field it is the boundary of
        {
            p.advFieldName = ts.next();
            ts.expect(";");
        }
        else if (key == "Prt")   // compressible::alphatWallFunction turbulent Prandtl number
        {
            p.Prt = ts.nextScalar();
            ts.expect(";");
        }
        // convectiveHeatTransfer's `L`, a scalar. Only a number is taken here: turbulentDigitalFilterInlet's `L`
        // is a tensor list, which the generic skip below consumes as before
        else if (key == "L" && isFoamNumber(ts.peek()))
        {
            p.convectiveL = ts.nextScalar();
            p.hasConvectiveL = true;
            ts.expect(";");
        }
        else if (key == "mixingLength")   // turbulentMixingLength*Inlet
        {
            p.mixingLength = ts.nextScalar();
            ts.expect(";");
        }
        // The non-ABL `Cmu`: the ABL branch above is gated on hasABL, so this is the
        // turbulent inlet's own entry (dead under kEpsilon, see PatchFieldData::Cmu).
        else if (key == "Cmu")
        {
            p.Cmu = ts.nextScalar();
            ts.expect(";");
        }
        else if (key == "freestreamValue")   // freestream/freestreamPressure farfield value (may be $internalField)
        {
            readValueOrInternal(ts, fd, p.valueUniform, p.uniformValue, p.values);
            p.hasValue = true;
            p.inletUniform = p.valueUniform;
            p.inletUniformValue = p.uniformValue;
            p.inletValues = p.values;
            p.hasInletValue = true;
            p.inletKey = key;
            ts.expect(";");
        }
        // `gradient` is fixedGradient's key, `refGradient` is mixed's. They fill the same slot
        // because they mean the same thing to the discretisation -- the difference is the (1-vf)
        // weight the kernels apply on a mixed patch (OF mixedFvPatchField.C:279-310).
        else if (key == "gradient" || key == "refGradient")
        {
            readValueOrInternal(ts, fd, p.gradientUniform, p.gradientUniformValue, p.gradientValues);
            p.hasGradient = true;
            ts.expect(";");
        }
        // mixedEnergy is OpenFOAM's own spelling for a mixed he patch (basicThermo maps
        // T `mixed` onto it), and it is what OF WRITES into an he output file -- so a
        // restart that read `type mixedEnergy` through a mixed-only gate lost its refValue
        // and rebuilt the patch around zero.
        // ...and codedMixed's, whose dictionary constructor is mixed's (codedMixedFvPatchField.C:167,
        // mixedFvPatchField.C:113-137): the factory builds it from all three, as a mixed
        // ...and exprMixed's, which reads it when present (exprMixedFvPatchField.C:172-184)
        // ...and directionMixed's (directionMixedFvPatchField.C:73-87)
        // ...and the mapped mixed pair's (mappedMixedFvPatchField.C:79-89, mappedMixedFieldFvPatchField.C:54-64)
        else if (key == "refValue"
                 && (p.type == "mixed" || p.type == "mixedEnergy" || p.type == "codedMixed"
                     || p.type == "exprMixed" || p.type == "directionMixed" || p.type == "mappedMixed"
                     || p.type == "mappedMixedField"))
        {
            readValueOrInternal(ts, fd, p.refValueUniform, p.refValueUniformValue, p.refValues);
            p.hasRefValue = true;
            ts.expect(";");
        }
        // fixedMean's and fixedMeanOutletInlet's meanValue (Function1<Type>::New): a bare value or `constant
        // <value>` is a Constant (Function1New.C:82-100), and `uniform <value>` the Uniform that derives from
        // it (Uniform.H:67), whose leading word Constant's constructor skips (Constant.C:66-69); any other form
        // is named for the refusal of the driver that would make the update
        else if (key == "meanValue" && (p.type == "fixedMean" || p.type == "fixedMeanOutletInlet"))
        {
            const std::string w = ts.peek();
            const bool bare = w == "(" || isFoamNumber(w);
            const bool constantWord = w == "constant" || w == "uniform";
            if (constantWord)
            {
                ts.next();
            }
            if (bare || constantWord)
            {
                p.meanValue = readFoamValue<T>(ts);
                p.hasMeanValue = true;
                ts.expect(";");
            }
            else
            {
                p.meanValueForm = (w == "{") ? std::string("a sub-dictionary") : w;
                if (!skipToSemicolon(ts))
                {
                    ts.expect(";");
                }
            }
        }
        else if (key == "sourceFieldName" && p.type == "copiedFixedValue")
        {
            p.sourceFieldName = ts.next();
            ts.expect(";");
        }
        else if (key == "valueFraction")
        {
            if (p.type == "directionMixed")
            {
                // directionMixed's valueFraction is a symmTensor field (directionMixedFvPatchField.H:68,
                // read at .C:84), which the scalar read below would end in an unnamed std::stod error on
                readUniformOrList(ts, p.dmVfUniform, p.dmVfUniformValue, p.dmVfValues);
                p.hasDmVf = true;
                ts.expect(";");
                continue;
            }
            // Always a SCALAR field, even on a vector patch (OF blends component-wise with one
            // fraction), so it cannot go through readValueOrInternal<T>.
            const std::string w = ts.peek();
            if (w == "uniform")
            {
                ts.next();
                p.vfUniform = true;
                p.vfUniformValue = foamReadScalar(ts.next());
            }
            else
            {
                ts.next();                      // nonuniform
                if (ts.peek() == "List<scalar>") ts.next();
                const int n = std::stoi(ts.next());
                ts.expect("(");
                p.vfValues.resize(static_cast<std::size_t>(n));
                for (int i = 0; i < n; ++i) p.vfValues[static_cast<std::size_t>(i)] = foamReadScalar(ts.next());
                ts.expect(")");
            }
            p.hasValueFraction = true;
            ts.expect(";");
        }
        // nutURoughWallFunction's roughness entries and atmNutWallFunction's z0Min: plain scalars (dict.get /
        // getCheckOrDefault). A value that is not a number is left to the unhandled-key skip, and the factory
        // then refuses the missing entry by name.
        else if ((key == "roughnessHeight" || key == "roughnessConstant" || key == "roughnessFactor"
                  || key == "z0Min")
                 && isFoamNumber(ts.peek()))
        {
            const scalar v = ts.nextScalar();
            ts.expect(";");
            if (key == "roughnessHeight")
            {
                p.roughnessHeight = v;
                p.hasRoughnessHeight = true;
            }
            else if (key == "roughnessConstant")
            {
                p.roughnessConstant = v;
                p.hasRoughnessConstant = true;
            }
            else if (key == "roughnessFactor")
            {
                p.roughnessFactor = v;
                p.hasRoughnessFactor = true;
            }
            else
            {
                p.z0Min = v;
                p.hasZ0Min = true;
            }
        }
        else if (key == "Ks" || key == "Cs")    // nutkRoughWallFunction's per-face scalarFields
        {
            const bool isKs = (key == "Ks");
            const std::string w = ts.peek();
            bool uni = false;
            scalar uval = 0;
            std::vector<scalar> vals;
            if (w == "uniform")
            {
                ts.next();
                uni = true;
                uval = foamReadScalar(ts.next());
                ts.expect(";");
            }
            else if (w == "nonuniform")
            {
                ts.next();
                if (ts.peek() == "List<scalar>") ts.next();
                const int n = std::stoi(ts.next());
                ts.expect("(");
                vals.resize(static_cast<std::size_t>(n));
                for (int i = 0; i < n; ++i) vals[static_cast<std::size_t>(i)] = foamReadScalar(ts.next());
                ts.expect(")");
                ts.expect(";");
            }
            else
            {
                // a bare number, or anything else: OpenFOAM's Field::assign stops on it
                p.roughFormError = key + " " + w;
                if (!skipToSemicolon(ts)) ts.expect(";");
            }
            if (isKs)
            {
                p.hasRoughKs = true;
                p.roughKsUniform = uni;
                p.roughKsUniformValue = uval;
                p.roughKsValues = std::move(vals);
            }
            else
            {
                p.hasRoughCs = true;
                p.roughCsUniform = uni;
                p.roughCsUniformValue = uval;
                p.roughCsValues = std::move(vals);
            }
        }
        else if (key == "patchType")
        {
            p.patchType = ts.next();
            patchWordEnd(ts, key, p.patchType);
        }
        // kLowReWallFunction's coefficients (dict.getOrDefault, kLowReWallFunctionFvPatchScalarField.C:91-102).
        // `C` is a common name, so it is taken only on that type; a non-number falls to the unhandled skip
        else if ((key == "Ceps2" || key == "Ck" || key == "Bk"
                  || (key == "C" && p.type == "kLowReWallFunction"))
                 && isFoamNumber(ts.peek()))
        {
            const scalar v = ts.nextScalar();
            ts.expect(";");
            if (key == "Ceps2")
            {
                p.kLowReCeps2 = v;
            }
            else if (key == "Ck")
            {
                p.kLowReCk = v;
            }
            else if (key == "Bk")
            {
                p.kLowReBk = v;
            }
            else
            {
                p.kLowReC = v;
            }
        }
        else if (key == "uPlusTable")
        {
            p.uPlusTable = ts.next();
            ts.expect(";");
        }
        else if (key == "useImplicit")
        {
            // a bool read through Switch (fvPatchFieldBase.C:109, bool.C:53-57)
            const std::string v = ts.next();
            p.useImplicit = FoamDict::switchWordsByHand()
                ? (v == "true" || v == "on" || v == "yes" || v == "y" || v == "t" || v == "1")
                : ofSwitchToken(ts, v, "useImplicit");
            ts.expect(";");
        }
        else if (key == "inletDirection")   // the pressure-directed inlets, mandatory there
        {
            if constexpr (std::is_same<T, vector>::value)
            {
                const std::string w = ts.peek();
                if (w == "uniform" || w == "nonuniform")
                {
                    readUniformOrList(ts, p.inletDirectionUniform, p.inletDirectionUniformValue,
                                      p.inletDirectionValues);
                    p.hasInletDirection = true;
                    ts.expect(";");
                }
                else
                {
                    p.inletDirectionForm = w;
                    skipToSemicolon(ts);
                }
            }
            else
            {
                // not a vector field: no class of this type reads it
                skipToSemicolon(ts);
            }
        }
        // translatingWallVelocity's wall velocity: `U constant (x y z);` or `U (x y z);`. Any other Function1
        // (table, sine, ...) is named and skipped whole, and the factory refuses it
        else if (key == "U" && (p.type == "totalPressure" || p.type == "uniformTotalPressure"
                                || p.type == "rotatingTotalPressure" || p.type == "fanPressure"))
        {
            p.totalUName = ts.next();
            ts.expect(";");
        }
        else if (key == "U" && p.type == "translatingWallVelocity")
        {
            if (ts.peek() == "constant")
            {
                ts.next();
            }
            if (ts.peek() == "(")
            {
                ts.expect("(");
                p.twU = vector{ts.nextScalar(), ts.nextScalar(), ts.nextScalar()};
                ts.expect(")");
                ts.expect(";");
                p.hasTwU = true;
            }
            else
            {
                p.twUForm = ts.peek();
                if (!skipToSemicolon(ts))
                {
                    ts.expect(";");
                }
            }
        }
        else if (key == "fixTangentialInflow" && p.type == "fixedNormalInletOutletVelocity")
        {
            p.fniovTangentialToken = ts.next();
            p.fniovTangential = ofSwitchToken(ts, p.fniovTangentialToken, "fixTangentialInflow");
            p.hasFniovTangential = true;
            ts.expect(";");
        }
        else if (key == "normalVelocity" && p.type == "fixedNormalInletOutletVelocity"
                 && ts.peek() == "{")
        {
            ts.expect("{");
            p.hasFniovNormal = true;
            while (!ts.eof() && ts.peek() != "}")
            {
                const std::string nk = ts.next();
                if (nk == ";")
                {
                    continue;
                }
                if (nk == "type")
                {
                    p.fniovNormalType = ts.next();
                    ts.expect(";");
                }
                else if (nk == "value")
                {
                    readUniformOrList(ts, p.fniovNormalUniform, p.fniovNormalUniformValue, p.fniovNormalValues);
                    p.hasFniovNormalValue = true;
                    ts.expect(";");
                }
                else
                {
                    if (p.fniovNormalOther.empty())
                    {
                        p.fniovNormalOther = nk;
                    }
                    if (!skipToSemicolon(ts))
                    {
                        ts.expect(";");
                    }
                }
            }
            ts.expect("}");
        }
        else if (key == "omega" && p.type == "rotatingPressureInletOutletVelocity")
        {
            if (ts.peek() == "constant")
            {
                ts.next();
            }
            if (ts.peek() == "(")
            {
                ts.expect("(");
                p.rpOmega = vector{ts.nextScalar(), ts.nextScalar(), ts.nextScalar()};
                ts.expect(")");
                ts.expect(";");
                p.hasRpOmega = true;
            }
            else
            {
                p.rpOmegaForm = ts.peek();
                if (!skipToSemicolon(ts))
                {
                    ts.expect(";");
                }
            }
        }
        else if (key == "fixedValue" && p.type == "fixedNormalSlip")
        {
            readValueOrInternal(ts, fd, p.fnsUniform, p.fnsUniformValue, p.fnsValues);
            p.hasFnsValue = true;
            ts.expect(";");
        }
        else if (key == "refValue" && p.type == "partialSlip")
        {
            readValueOrInternal(ts, fd, p.refValueUniform, p.refValueUniformValue, p.refValues);
            p.hasRefValue = true;
            ts.expect(";");
        }
        else if (key == "writeValue" && (p.type == "partialSlip" || p.type == "fixedNormalSlip"))
        {
            p.slipWriteValue = ofSwitchToken(ts, ts.next(), "writeValue");
            ts.expect(";");
        }
        else if (key == "tangentialVelocity")   // pressureInletOutletVelocity, optional
        {
            p.hasTangentialVelocity = true;
            // PARSED ONLY FOR pressureInletOutletVelocity: swirlInletVelocity names the same key
            // as a Function1<scalar> (`tangentialVelocity constant 100;`, .H:56), and reading
            // that as a vectorField stopped the case on a parse error before the factory's
            // refusal of the type could name it. A key written before `type` is not parsed
            // either; the claim refuses it by name (tvUnparsed).
            if constexpr (std::is_same<T, vector>::value)
            {
                if (p.type != "pressureInletOutletVelocity")
                {
                    p.tvUnparsed = true;
                    skipToSemicolon(ts);
                }
                else if (ts.peek() == "(" || isFoamNumber(ts.peek()))
                {
                    // Field.C:254-259: a bare `(a b c)` is a FatalIOError for a Field entry --
                    // but only on a patch with faces (Field.C:216, `if (len)`), which this
                    // reader cannot see; the claim refuses it where OpenFOAM would stop
                    p.tvBare = true;
                    skipToSemicolon(ts);
                }
                else
                {
                    readValueOrInternal(ts, fd, p.tvUniform, p.tvUniformValue, p.tvValues);
                    ts.expect(";");
                }
            }
            else
            {
                // not a vector field: no class of this type reads it
                skipToSemicolon(ts);
            }
        }
        else if (key == "freestreamBC")
        {
            // dict.subDict (freestreamFvPatchField.C:77): an entry that is not a dictionary is OpenFOAM's FatalIOError,
            // where the free stream comes from it
            p.hasFreestreamBC = true;
            if (ts.peek() != "{")
            {
                p.freestreamBCError = "its `freestreamBC` is not a dictionary";
                if (!skipToSemicolon(ts)) ts.expect(";");
            }
            else
            {
                auto sub = std::make_shared<PatchFieldData<T>>();
                sub->name = p.name;
                sub->sourcePath = p.sourcePath;
                sub->subDictKey = "freestreamBC";
                try
                {
                    readPatchEntry(ts, fd, path, *sub);
                    p.freestreamBC = std::move(sub);
                }
                catch (const std::exception& e)
                {
                    p.freestreamBCError = e.what();
                }
            }
        }
        else if ((key == "outOfBounds" || key == "interpolationScheme") && ts.peek() != "{")
        {
            // a Function1 table's keys at the patch's level: TableBase reads them from the patch dictionary when no
            // <key>Coeffs dictionary is there (Function1New.C:121-132, TableBase.C:69-86); applyTableKeys hands them on
            const std::string v = ts.next();
            ts.expect(";");
            (key == "outOfBounds" ? p.tableKeyWords[""].first : p.tableKeyWords[""].second) = v;
        }
        else if (key.size() > 6 && key.compare(key.size() - 6, 6, "Coeffs") == 0 && ts.peek() == "{")
        {
            // any other <key>Coeffs dictionary: where TableBase reads <key>'s table keys in its place
            // (Function1New.C:121-132), whatever else it holds
            const std::string stem = key.substr(0, key.size() - 6);
            p.tableCoeffsSeen.insert(stem);
            ts.expect("{");
            while (!ts.eof() && ts.peek() != "}")
            {
                const std::string ck = ts.next();
                if ((ck == "outOfBounds" || ck == "interpolationScheme") && ts.peek() != "{")
                {
                    const std::string v = ts.next();
                    ts.expect(";");
                    (ck == "outOfBounds" ? p.tableKeyWords[stem].first : p.tableKeyWords[stem].second) = v;
                }
                else if (!skipToSemicolon(ts))
                {
                    ts.expect(";");
                }
            }
            ts.expect("}");
        }
        else
        {
            // skip any other (unhandled) entry: a plain value up to its ';', or a whole
            // sub-dictionary (which carries no ';' of its own)
            if (!skipToSemicolon(ts)) ts.expect(";");
        }
    }
    ts.expect("}");
    if (p.type == "uniformTotalPressure" && (p0ConstWord || (p0Inline && !p0CoeffsHave))
        && p.tableCoeffsSeen.count("p0") && !p0CoeffsAlways())
    {
        throw std::runtime_error("brae: " + path + ": patch " + p.name + ": p0 `" + (p0ConstWord ? "constant" : "table")
                                 + "` beside a p0Coeffs dictionary, which OpenFOAM builds p0 from (Function1New.C:118-128, "
                                 "Constant.C:51-76, Table.C:44-82); not ported, refused");
    }
    if (p0CoeffsHave && p0TableWord)
    {
        if (p.unsupportedFunction1 == "table (no p0Coeffs entry)") p.unsupportedFunction1.clear();
        setP0Table(p, std::move(p0CoeffsPts));
    }
    applyTableKeys(p, path);
    resolveFunction1Forms(p, path);
    if (p.type == "timeVaryingMappedFixedValue")
    {
        // OF requires constant/boundaryData/<patch>; do NOT swallow a read failure into a silent
        // zeroGradient/fixedValue fallback -- rethrow with context so the misconfiguration is detected.
        try
        {
            readTimeVaryingMapped(path, p.name, p);
        }
        catch (const std::exception& e)
        {
            throw std::runtime_error("brae: timeVaryingMappedFixedValue on patch '" + p.name +
                "' requires constant/boundaryData/" + p.name + " (points + a time dir); read failed: " + e.what());
        }
    }
    // THE SUBLAYER BLENDER (`blending`, `n`) is checked and resolved where the patch is built, by the
    // factory's resolveWallBlender (fv_patch_field.cuh): it knows whether the driver's closures blend per
    // face (WallFunctionScope), which this reader does not.
    // A per-patch wall-function coefficient a driver will NOT apply per patch: said so, with
    // the value the case wrote and the one it runs (item 16h). Silence here is what let
    // turbineSiting's `kappa 0.4` on its terrain epsilonWallFunction run at 0.41. The drivers
    // that honour them per face say so before reading (perPatchWallCoeffsHonoured): the
    // rhoSimpleFoam mirror, interFoam, rhoCentralFoam's closure and the legacy
    // simpleFoam/pimpleFoam/rhoSimpleFoam closure (turbulence_setup.cuh readTurbulenceFields).
    if (p.type.find("WallFunction") != std::string::npos && !brae::perPatchWallCoeffsHonoured()
        && !(p.type == "epsilonWallFunction" && brae::epsilonWallCoeffsHonoured()))
    {
        auto announce = [&](const char* key, bool has, scalar v, scalar def)
        {
            if (!has || v == def) return;
            noticeApproximated("boundaryField/" + p.name + "/" + key,
                "the " + p.type + " patch writes " + key + " " + std::to_string(v) +
                "; brae applies its model-wide value (OpenFOAM: wallFunctionCoefficients.C reads it "
                "per patch, default " + std::to_string(def) + ") -- not honoured per patch");
        };
        announce("Cmu",   p.hasWfCmu,   p.wfCmu,   0.09);
        announce("kappa", p.hasWfKappa, p.wfKappa, 0.41);
        announce("E",     p.hasWfE,     p.wfE,     9.8);
    }
    // psi's default is the patch type's: totalPressure "none" (the member's default), waveTransmissive and
    // totalTemperature "thermo:psi" (waveTransmissiveFvPatchField.C:76, totalTemperatureFvPatchScalarField.C:79,
    // getOrDefault). OpenFOAM's write() leaves psi out when it is that default, so a field OpenFOAM wrote
    // (mapFields, a restart) carried no psi and read here as "none" (2026-11-19).
    if (!p.psiGiven && (p.type == "waveTransmissive" || p.type == "totalTemperature")) p.psiName = "thermo:psi";
    // p0 has no default in OpenFOAM: totalPressure reads it as a Field (totalPressureFvPatchScalarField.C:67) and
    // uniformTotalPressure as a Function1 (uniformTotalPressureFvPatchScalarField.C:68), and either stops without
    // it. brae's writer spelled p0 `inletValue` until 2026-11-19, and this read that in its place:
    //  * totalPressure: the written inletValue IS p0 (a field the solve never changes), so a restart from brae's
    //    own older output keeps running, unchanged, with a notice; the next write spells it `p0`;
    //  * uniformTotalPressure: the written inletValue was the table at t = 0, so a restart ran on with p0 held
    //    there (pimpleFoam/RAS/TJunction: U 2.3 % and p 5.6 % off the uninterrupted run ten steps later). The
    //    table is not in the file, so it is refused, as OpenFOAM refuses it.
    if (p.type == "totalPressure" && !p.hasP0 && p.hasInletValue && p.totalRefKey.empty())
    {
        noticeEquivalent("boundaryField/" + p.name + " in " + path,
            "a totalPressure with its p0 under `inletValue`, as brae wrote it before 2026-11-19, is read as p0 "
            "(the same value); OpenFOAM requires the key `p0` and refuses this file, and brae's next write uses it");
        p.totalRefKey = "p0";
        p.hasP0 = true;
    }
    if ((p.type == "totalPressure" || p.type == "uniformTotalPressure") && !p.hasP0)
        throw std::runtime_error("brae: boundaryField/" + p.name + " in " + path + " is a " + p.type +
            " with no `p0` entry, which OpenFOAM requires (" + p.type + "FvPatchScalarField.C, no default)" +
            (p.type == "uniformTotalPressure"
                 ? ". brae wrote p0 as `inletValue`, its value at t = 0, before 2026-11-19: copy the p0 table "
                   "from the case's 0/ file in its place"
                 : std::string()));
    // An atmNutkWallFunction with no z0 ran here on a z0 of 0.1 where OpenFOAM stops at the read with
    // "Missing or invalid PatchFunction1 entry: z0" (ctest bc_row_atmNutkWallFunction_entries, four drivers,
    // Arrhenius 6715583). CONTROL BRAE_CONTROL_ATM_Z0_DEFAULT=1: the 0.1, as before
    static const bool atmZ0Default = std::getenv("BRAE_CONTROL_ATM_Z0_DEFAULT") != nullptr;
    if (p.type == "atmNutkWallFunction" && !p.hasAblZ0 && !atmZ0Default)
    {
        throw std::runtime_error("brae: boundaryField/" + p.name + " in " + path + " is an atmNutkWallFunction "
            "with no `z0` entry, which OpenFOAM requires (atmNutkWallFunctionFvPatchScalarField.C:161, "
            "PatchFunction1::New with no default)");
    }
    // An atmBoundaryLayerInlet* with no z0 ran here on a z0 of 0.1 (and with no d on 0, no Uref or Zref on 0, no
    // flowDir on (1 0 0), no zDir on (0 0 1)) where OpenFOAM stops at the read: atmBoundaryLayer's dictionary
    // constructor takes all six with no default (atmBoundaryLayer.C:75-80). Gate tests/bc_rows/abl_inlet_entries.py.
    // CONTROL BRAE_CONTROL_ABL_ENTRY_DEFAULTS=1: the defaults, as before
    static const bool ablEntryDefaults = std::getenv("BRAE_CONTROL_ABL_ENTRY_DEFAULTS") != nullptr;
    if (p.type.rfind("atmBoundaryLayerInlet", 0) == 0 && !ablEntryDefaults)
    {
        const std::pair<const char*, bool> required[] = {
            {"flowDir", p.hasAblFlowDir},
            {"zDir", p.hasAblZDir},
            {"Uref", p.hasAblUref},
            {"Zref", p.hasAblZref},
            {"z0", p.hasAblZ0},
            {"d", p.hasAblD},
        };
        for (const std::pair<const char*, bool>& r : required)
        {
            if (r.second)
            {
                continue;
            }
            throw std::runtime_error("brae: boundaryField/" + p.name + " in " + path + " is an " + p.type
                + " with no `" + r.first + "` entry, which OpenFOAM requires (atmBoundaryLayer.C:75-80, "
                "read with no default)");
        }
    }
    if (p.type == "uniformMixed" && p.hasUniformFn1 && !p.hasUmValue)
        throw std::runtime_error("brae: boundaryField/" + p.name + " in " + path + " is a uniformMixed whose "
            "`uniformValue` comes before its `type`; brae reads the generic family's entries after the type");
    finishGenericEntry(p);
}

// A field file's repeats and directives, which OpenFOAM resolves as it reads: refused by name where they would differ.
// CONTROL BRAE_CONTROL_FIELD_ENTRIES_UNREFUSED=1: read as they stand, as before
struct FieldEntryChecks
{
    std::string path;
    std::string mode;                                           // a directive under which a repeat reads otherwise
    std::vector<std::string> repeats;                           // keywords written more than once
    std::map<std::string, std::pair<std::size_t, std::size_t>> patches;   // each patch entry's tokens, first written
    // entry::globalInputMode where the reader stands, as the last #inputMode set it: merge for `merge`, `default` or a
    // name it does not know (inputMode.C:101-135)
    std::string global = "merge";

    static bool unrefused()
    {
        return dictControl("BRAE_CONTROL_FIELD_ENTRIES_UNREFUSED", "a field file's repeats and directives are read "
                                                                   "as they stand");
    }
    void refuse(const std::string& what) const
    {
        if (!unrefused())
        {
            throw std::runtime_error("brae: " + path + ": " + what + ", which OpenFOAM resolves as it reads the file "
                                     "(entryIO.C:301-380, removeEntry.C:54-87, inputMode.C:139-185) and brae's field "
                                     "reader does not. Refused.");
        }
    }
    // a top-level directive the reader met: #remove's words read, a mode recorded
    void directive(const std::string& t, TokenStream& ts)
    {
        if (t == "#remove")
        {
            std::vector<std::string> names;
            if (ts.peek() == "(")
            {
                ts.next();
                while (!ts.eof() && ts.peek() != ")")
                {
                    names.push_back(ts.next());
                }
                ts.expect(")");
            }
            else
            {
                names.push_back(ts.next());
            }
            for (const std::string& n : names)
            {
                const bool quoted = n.size() >= 2 && n.front() == '"' && n.back() == '"';
                for (const char* k : {"dimensions", "internalField", "boundaryField"})
                {
                    bool hit = !quoted && n == k;
                    if (quoted)
                    {
                        try
                        {
                            hit = compileFoamWordRe(n.substr(1, n.size() - 2)).match(std::string(k));   // #remove's wordRe
                        }
                        catch (...)
                        {
                            hit = true;
                        }
                    }
                    if (hit)
                    {
                        refuse("`#remove " + n + "` takes away `" + k + "`");
                    }
                }
            }
        }
        else if (t == "#inputMode")
        {
            const std::string m = ts.next();
            if (m != "merge" && m != "default")
            {
                mode = t + " " + m;
            }
            global = m == "overwrite" || m == "protect" || m == "warn" || m == "error" ? m : std::string("merge");
        }
        else if (t == "#default" || t == "#overwrite" || t == "#warn" || t == "#error")
        {
            mode = t;
        }
    }
    // a patch entry read, its tokens from `from` to the cursor
    void patch(const std::string& name, const TokenStream& ts, std::size_t from)
    {
        const std::size_t to = ts.position();
        for (std::size_t i = from; i < to; ++i)
        {
            const std::string& w = ts.tokenAt(i);
            if (w.size() > 1 && w[0] == '#')
            {
                refuse("`" + w + "` in boundaryField/" + name);
            }
        }
        const auto it = patches.find(name);
        if (it == patches.end())
        {
            patches.emplace(name, std::make_pair(from, to));
            return;
        }
        const auto [a, b] = it->second;
        bool same = b - a == to - from;
        for (std::size_t k = 0; same && k < to - from; ++k)
        {
            same = ts.tokenAt(a + k) == ts.tokenAt(from + k);
        }
        if (!same)
        {
            refuse("boundaryField/" + name + " written twice, which OpenFOAM merges (dictionary.C:806-848) where brae "
                   "takes the first");
        }
        repeats.push_back("boundaryField/" + name);
    }
    // a boundaryField keyword written again, which entry::New resolves under the #inputMode in force (entryIO.C:309-372).
    // True where protect keeps the entry written first and drops the repeat (:317-336), as brae then does: a value kept
    // under a block's keyword names no patch field and hides the patterns from that patch (findPatchEntry). error stops
    // OpenFOAM, "duplicate entry" (:339-344); under warn the repeat's add fails
    // (dictionary.C:700-707) and ends boundaryField's read, the rest read as the file's own entries up to its `}`, which
    // stops OpenFOAM (entryIO.C:152-158): brae stops with each. False under merge and overwrite, which the reader follows.
    // CONTROL BRAE_CONTROL_FIELD_REPEAT_MODE_MERGE=1: every repeat read as under merge, as before
    bool repeatDropped(const std::string& name) const
    {
        if (global == "merge" || global == "overwrite"
            || dictControl("BRAE_CONTROL_FIELD_REPEAT_MODE_MERGE", "a boundaryField keyword written again is read as "
                                                                   "under #inputMode merge, whatever the mode"))
        {
            return false;
        }
        const std::string head = "brae: " + path + ": boundaryField/" + name + " written twice under #inputMode " + global;
        if (global == "error")
        {
            throw std::runtime_error(head + ": OpenFOAM stops on the repeat, \"duplicate entry: " + name
                                     + "\" (entryIO.C:339-344), and brae stops with it.");
        }
        if (global == "warn")
        {
            throw std::runtime_error(head + ": OpenFOAM's add of the repeat fails (dictionary.C:700-707) and ends its read "
                                     "of boundaryField, the rest read as the file's own entries up to boundaryField's "
                                     "`}`, which stops it, \"Unexpected '}' while reading dictionary entry\" "
                                     "(entryIO.C:152-158), and brae stops with it.");
        }
        return true;
    }
    void finish() const
    {
        if (!mode.empty() && !repeats.empty())
        {
            refuse("`" + mode + "` and `" + repeats.front() + "` written twice");
        }
    }
};

template <typename T>
inline FieldData<T> readField(const std::string& path)
{
    TokenStream ts(path, /*expandVars=*/true);   // expand in-file $macros (e.g. Uinlet (0 1 0); ... $Uinlet)
    FieldData<T> fd;
    FieldEntryChecks checks{path, {}, {}, {}};
    bool internalRead = false;
    bool boundaryRead = false;

    while (!ts.eof())
    {
        const std::string t = ts.next();
        if (t.size() > 1 && t[0] == '#')
        {
            checks.directive(t, ts);
        }
        else if (t == "internalField")
        {
            if (internalRead)
            {
                checks.repeats.push_back(t);
            }
            internalRead = true;
            readUniformOrList(ts, fd.internalUniform, fd.internalUniformValue, fd.internalField);
            ts.expect(";");
        }
        else if (t == "boundaryField")
        {
            if (boundaryRead)
            {
                checks.repeats.push_back(t);
            }
            boundaryRead = true;
            ts.expect("{");
            // the keywords written as values here, each with whether it was quoted, and every keyword where its first
            // write lists it: a later write of a keyword replaces or merges into the entry in place (dictionary.C:641-666)
            std::map<std::string, bool> values;
            std::map<std::string, std::size_t> listed;
            // a pattern written again goes first among the patterns, as one written new does (dictionary.C:653-666)
            std::map<std::string, std::size_t> valueAt;
            const auto patternsNow = [&] {
                return static_cast<std::size_t>(std::count_if(fd.boundary.begin(), fd.boundary.end(),
                                                              [](const PatchFieldData<T>& e) { return e.pattern; }));
            };
            // CONTROL BRAE_CONTROL_FIELD_VALUE_BLOCK_OWN=1: a block written for a keyword a value was written for keeps
            // its own quoting and is listed where it is read
            const bool valueBlockOwn = dictControl("BRAE_CONTROL_FIELD_VALUE_BLOCK_OWN", "a block written after a value "
                                                   "for its keyword keeps its own quoting and place");
            while (ts.peek() != "}")
            {
                // a quoted keyword is a pattern; one holding a `/` is a scoped name instead (entryIO.C:295-305), as
                // FoamDict reads it
                const bool quoted = ts.quotedAt(ts.position()) && ts.peek().find('/') == std::string::npos;
                const std::string pname = ts.next();
                if (pname.size() > 1 && pname[0] == '#')
                {
                    checks.refuse("`" + pname + "` in boundaryField");
                }
                if (ts.peek() != "{")
                {
                    // Non-sub-dict entry at the boundaryField level: a leftover variable definition spliced from an
                    // #include'd ABLConditions/initialConditions at that scope (e.g. "Uref 10.0;", referenced later
                    // via $z0 -- turbineSiting). OpenFOAM keeps these as dict variables; brae's $-expansion has already
                    // resolved the references, so skip the definition to its ';'. Real patches are always "name { ... }".
                    // A value written for a keyword a block was written for replaces the block (dictionary.C:653-666),
                    // which then names no patch: brae keeps the block, so it refuses
                    const bool block = std::any_of(fd.boundary.begin(), fd.boundary.end(),
                                                   [&](const PatchFieldData<T>& e) { return e.name == pname; });
                    if ((block || values.count(pname) > 0) && checks.repeatDropped(pname))
                    {
                        skipToSemicolon(ts);   // the entry written first kept, this value read and dropped
                        ts.expect(";");
                        continue;
                    }
                    if (block)
                    {
                        checks.refuse("boundaryField/" + pname + " written as a block and then as a value, which "
                                      "replaces the block (dictionary.C:653-666)");
                    }
                    values.emplace(pname, quoted);
                    listed.emplace(pname, listed.size());
                    valueAt[pname] = patternsNow();
                    skipToSemicolon(ts);
                    ts.expect(";");
                    continue;
                }
                // a block written for a keyword a value was written for replaces the value under the value's keyword,
                // quoted or not, whatever the block's own quoting (entryIO.C:300-315, :363-368), and in the value's place
                // in the list (dictionary.C:653-666): a literal one is listed there (below), where the group pass takes
                // the last group entry in that order (GeometricBoundaryField.C:240-268), and a pattern is tried first,
                // as the block's place here gives it (dictionary.C:661-666)
                const auto value = values.find(pname);
                if ((value != values.end() || std::any_of(fd.boundary.begin(), fd.boundary.end(),
                                                          [&](const PatchFieldData<T>& e) { return e.name == pname; }))
                    && checks.repeatDropped(pname))
                {
                    skipToSemicolon(ts);   // the block written first kept, this one read and dropped
                    continue;
                }
                PatchFieldData<T> p;
                p.name = pname;
                p.pattern = value != values.end() && !valueBlockOwn ? value->second : quoted;
                listed.emplace(pname, listed.size());
                p.sourcePath = path;
                const std::size_t from = ts.position();
                readPatchEntry(ts, fd, path, p);
                checks.patch(pname, ts, from);
                // a keyword written again is the entry written first, which keeps its keyword, quoted or not
                // (entryIO.C:313-315, dictionary.C:641-648): the repeat, the same entry (checks.patch), adds none of its
                // own. CONTROL BRAE_CONTROL_FIELD_REPEAT_QUOTING_OWN=1: each write kept with its own quoting, as before
                const bool again = std::any_of(fd.boundary.begin(), fd.boundary.end(),
                                               [&](const PatchFieldData<T>& e) { return e.name == pname; });
                if (!again || dictControl("BRAE_CONTROL_FIELD_REPEAT_QUOTING_OWN", "a boundaryField keyword written "
                                          "twice keeps each write's quoting"))
                {
                    fd.boundary.push_back(std::move(p));
                }
            }
            ts.expect("}");
            for (const auto& [name, pattern] : values)
            {
                if (std::none_of(fd.boundary.begin(), fd.boundary.end(),
                                 [&](const PatchFieldData<T>& e) { return e.name == name; }))
                {
                    fd.boundaryValues.push_back({name, pattern, valueAt.at(name)});
                }
            }
            // the literal keywords in the dictionary's order, each where its first write lists it; the patterns stay in
            // the order the field's dictionary tries them (findPatchEntry)
            if (!values.empty() && !valueBlockOwn)
            {
                std::vector<std::size_t> slots;
                std::vector<PatchFieldData<T>> literal;
                for (std::size_t i = 0; i < fd.boundary.size(); ++i)
                {
                    if (!fd.boundary[i].pattern)
                    {
                        slots.push_back(i);
                        literal.push_back(std::move(fd.boundary[i]));
                    }
                }
                std::stable_sort(literal.begin(), literal.end(),
                                 [&](const PatchFieldData<T>& a, const PatchFieldData<T>& b)
                                 { return listed.at(a.name) < listed.at(b.name); });
                for (std::size_t k = 0; k < slots.size(); ++k)
                {
                    fd.boundary[slots[k]] = std::move(literal[k]);
                }
            }
        }
        // dimensions and other top-level entries are skipped token-by-token.
    }
    checks.finish();
    // BRAE_RENUMBER: a vol field's cells into the run's order. A surface field's internal faces are taken there by
    // readSurfaceField, which knows whether the field is a flux; a point field's points keep their numbers. Any other
    // list the run cannot place is refused rather than read in the files' order onto a renumbered mesh.
    if (caseOrder().active && !fd.internalUniform)
    {
        // the header's class says what the values sit on (the token stream skips the header)
        const std::string fieldClass = foamClass(path);
        if (fieldClass.rfind("vol", 0) == 0)
        {
            cellsToRunOrder(fd.internalField, path);
        }
        else if (fieldClass.rfind("surface", 0) != 0 && fieldClass.rfind("point", 0) != 0)
        {
            throw std::runtime_error("brae: BRAE_RENUMBER=" + caseOrder().method + ": " + path + " is a '" + fieldClass
                                     + "' with a nonuniform internalField, which brae cannot place in the renumbered "
                                     "mesh: run without BRAE_RENUMBER");
        }
    }
    return fd;
}

} // namespace brae
